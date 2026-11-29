"""Bind sources, generate disjoint path releases and load closed-bar inputs."""
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow as pa
from threadpoolctl import threadpool_limits

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
LIMITS = threadpool_limits(limits=1)
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LANE = PARENT.parent
WAVE = LANE / "market_math_wave1_20261129"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(PARENT))

import common as prior
import project_features as project
from rulers import build as rulers
from path_bounds import FIELDS, day_paths

MARKETS = ("EURUSD", "USTech")
FRAMES = (5, 15)
KEY = ["date_id", "t", "side"]
PROTOCOL_PIN = "3c7a6b86c039fb1f08d0ee7640777cf511147257ff56034342bd09b4b031867d"
WAVE_PIN = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
INTRO = Path("market_math_research_agenda_shopster_20261129") / "EXPeriments_01_20.csv"
INTRO_PIN = "15fc6d2cf2008058ecce6e450f20ed865b99eb88ab86f7e19dbb0a3e9945adad"
TRAIN_STOP = (int(pd.Timestamp("2016-12-19").value // 60_000_000_000),
              int(pd.Timestamp("2016-12-19").value // 86_400_000_000_000))
CAL_STOP = (int(pd.Timestamp("2017-12-18").value // 60_000_000_000),
            int(pd.Timestamp("2017-12-18").value // 86_400_000_000_000))
CODE = ("PROTOCOL.md", "remaining_adr.py", "path_bounds.py", "fit_remaining.py")
PROJ = project.MOMENTUM + ("macd_gap", "rads_slope")
ORDINARY = [
    "side", "time_frac", "left_min", "horizon", "spread_bps", "cost_bps", "adr_bps",
    "span_bps", "distance_fav_bps", "distance_adv_bps", "coverage", "risk_bps",
    "return15", "return60", "vol15", "vol60", "bar_return", "bar_location",
    "session_disp_bps", "eff15", "eff60", "compression", "location60", "old_same_break",
]
EXTRA = {
    "ordinary": [],
    "adr10": ["used10"],
    "adr14": ["used14"],
    "adr20": ["used20"],
    "slot": ["used_slot"],
    "state": ["used_vol"] + [f"project_{name}" for name in PROJ],
}
FEATURE_COLUMNS = sorted((set(ORDINARY) - {"horizon", "span_bps", "distance_fav_bps",
                                         "distance_adv_bps", "session_disp_bps", "side"})
                         | set(KEY) | {"year", "seen", "adr", "session_displacement"})
RANGE_COLUMNS = KEY + ["span_bps", "sf_location", "since_open_complete", "used10", "used14", "used20"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Input or stage digest changed: {path}")
    return path


def write_json(name, obj):
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    with (ROOT / name).open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_frame(name, f):
    target = ROOT / name
    if target.exists():
        raise FileExistsError(target)
    scratch = ROOT / (name + ".partial")
    if name.endswith(".csv"):
        f.to_csv(scratch, index=False)
    else:
        f.to_parquet(scratch, index=False, compression="zstd")
    scratch.rename(target)


def seal(name, paths, **meta):
    write_json(name, {"files": {str(k): digest(ROOT / k) for k in paths}, **meta, "utc": utc()})


def verify(name):
    obj = load(ROOT / name)
    for path, sha in obj["files"].items():
        require(ROOT / path, sha)
    return obj


def read_table(path, **kwargs):
    return pd.read_parquet(path, use_threads=False, **kwargs)


def session_table(m):
    s = prior.days(m).query("admitted").sort_values("date_id")
    assert s.session.between("2013-01-01", "2021-12-20").all()
    return s


def register():
    require(ROOT / "PROTOCOL.md", PROTOCOL_PIN)
    require(WAVE / "DELIVERY.json", WAVE_PIN)
    require(LANE / INTRO, INTRO_PIN)
    require(prior.EARLY / "DELIVERY.json", prior.EARLY_SHA)
    require(prior.OLD / "DELIVERY.json", prior.BASE_SHA)
    for name in ("common.py", "rulers.py", "INPUTS.json", "SOURCE_LIMITS.json"):
        prior.bound(WAVE, name)
    bind = {
        str(p): digest(p)
        for p in (WAVE / "DELIVERY.json", LANE / INTRO, PARENT / "BRIEF.md",
                  PARENT / "SOURCE_MAP.md", PARENT / "project_features.py",
                  prior.EARLY / "DELIVERY.json", prior.OLD / "DELIVERY.json",
                  WAVE / "common.py", WAVE / "rulers.py", WAVE / "INPUTS.json",
                  prior.OLD / "leg_sources.py", prior.LANE / "multi_market_ew" / "panel_market.py",
                  prior.LANE / "multi_market_ew" / "SOURCES.json")
    }
    project.manifest()
    for m in MARKETS:
        prior.bound(prior.OLD, f"SESSIONS_{m}.parquet")
        for frame in FRAMES:
            name = f"FEATURES_{m}_{frame}.parquet"
            for src in (prior.EARLY, WAVE):
                p = prior.bound(src, name)
                bind[str(p)] = digest(p)
            tag = f"04_development_tapes/{m}-{frame}m"
            p = project.ARCHIVE / tag / "COMPLETE.json"
            bind[str(p)] = project.manifest()[tag + "/COMPLETE.json"]
            require(p, bind[str(p)])
    for p in CODE:
        bind[p] = digest(ROOT / p)
    write_json("REGISTRATION.json", {
        "files": bind, "reserve_start": "2022-01-01",
        "last_evaluated_session": "2021-12-20", "new_forward_labels": 0, "utc": utc(),
    })


def phase_dates(f, phase):
    if phase == "train":
        return (f.date_id < TRAIN_STOP[1]) & (f.mature_minute < TRAIN_STOP[0])
    if phase == "gate":
        return f.year.eq(2017) & (f.date_id < CAL_STOP[1]) & (f.mature_minute < CAL_STOP[0])
    if phase == "forward":
        return f.year.between(2018, 2021)
    raise ValueError(phase)


def outcome_release(m, phase):
    verify("REGISTRATION.json")
    if phase == "forward":
        verify("FORECAST_LOCK.json")
    elif phase != "prior":
        raise ValueError(phase)
    names = [f"OUTCOMES_{phase}_{m}_{fr}.parquet" for fr in FRAMES]
    if any((ROOT / name).exists() for name in names):
        raise FileExistsError(names)
    days = session_table(m)
    wanted = days.year.ge(2018) if phase == "forward" else days.year.le(2017)
    days = days.loc[wanted]
    tape = prior.source.Tape(m)
    assert tape.receipt["latest_decoded_normalized_minute"] < "2022-01-01"
    increment = prior.source.numbers(m)[0]
    chunks = {fr: [] for fr in FRAMES}
    for day in days.itertuples(index=False):
        _, executable = prior.source.market_day(tape, day.open_minute, day.close_minute)
        for frame in FRAMES:
            data = day_paths(executable, frame, day.adr, increment)
            n = len(data) // 2
            f = pd.DataFrame(data, columns=FIELDS)
            f["date_id"] = np.int32(day.date_id)
            f["t"] = np.repeat(np.arange(1, n+1, dtype=np.int16)*frame, 2)
            f["side"] = np.tile(np.array([1, -1], dtype=np.int8), n)
            chunks[frame].append(f)
    for frame, name in zip(FRAMES, names, strict=True):
        f = pd.concat(chunks[frame], ignore_index=True)
        assert not f.duplicated(KEY).any()
        write_frame(name, f)
        print(phase, m, frame, len(f), flush=True)
    seal(f"OUTCOMES_{phase}_{m}.json", names, tape=tape.receipt,
         first_session=str(days.session.min()), last_session=str(days.session.max()))


def decision_features(m, frame, span):
    """Earlier issued features and only the project momentum values at a closed bar."""
    name = f"FEATURES_{m}_{frame}.parquet"
    filters = [("year", ">=", 2018)] if span == "forward" else None
    base = read_table(prior.bound(prior.EARLY, name), columns=FEATURE_COLUMNS, filters=filters)
    extra = read_table(prior.bound(WAVE, name), columns=RANGE_COLUMNS, filters=filters)
    pd.testing.assert_frame_equal(base[KEY], extra[KEY])
    x = pd.concat((base, extra.drop(columns=KEY)), axis=1)
    d = session_table(m).set_index("date_id")
    x["decision_minute"] = x.date_id.map(d.open_minute) + x.t
    x["mature_minute"] = np.minimum(x.decision_minute + 60, x.date_id.map(d.close_minute) - 1) + 1
    assert x.year.le(2021).all() and x.decision_minute.notna().all()
    assert x.mature_minute.max() < project.HIGH
    assert not x.duplicated(KEY).any()
    x["issued"] = x.seen & x.adr.gt(0)
    x["common"] = x.issued & x.since_open_complete.eq(1) & x[
        ["used10", "used14", "used20"]].notna().all(axis=1)
    x["horizon"] = np.minimum(60, x.left_min) - 1
    x["distance_fav_bps"] = x.span_bps * (1 - x.sf_location) / 2
    x["distance_adv_bps"] = x.span_bps * (1 + x.sf_location) / 2
    x["session_disp_bps"] = x.session_displacement * x.adr_bps
    x["slot"] = np.floor(x.time_frac.fillna(0) * 12).astype("int8").clip(0, 11)
    x["prior_vol"] = x.vol60.fillna(x.vol15)
    x["project_clock"] = False
    for name in PROJ:
        x[f"project_{name}"] = np.float32(np.nan)
    ok = x.issued & x.decision_minute.ge(project.LOW)
    values, clock = project.lookup(m, frame, x.loc[ok, "decision_minute"].to_numpy("int64"),
                                    x.loc[ok, "side"].to_numpy(), fields=PROJ)
    x.loc[ok, "project_clock"] = clock
    x.loc[ok, [f"project_{name}" for name in PROJ]] = values.to_numpy()
    return x


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["register"]:
            register()
        case ["paths", market, phase] if market in MARKETS:
            outcome_release(market, phase)
        case _:
            raise ValueError("Use register or paths MARKET prior|forward")
