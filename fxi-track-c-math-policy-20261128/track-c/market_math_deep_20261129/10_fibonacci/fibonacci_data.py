"""Causal physical swings, exact supplied projections, and the matched clock roster."""
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow as pa
from numba import njit
from threadpoolctl import threadpool_limits

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
LIMIT = threadpool_limits(limits=1)
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LANE = PARENT.parent
WAVE = LANE / "market_math_wave1_20261129"
ORIGINAL = LANE / "multi_market_ew"
CONTEXT = PARENT / "shared_context"
DEFAULTS = PARENT / "shared_ew_source" / "fib_extension_defaults_v1_20261118" / "DEFAULT_RATIOS.json"
REGISTRY = LANE / "market_math_research_agenda_shopster_20261129" / "EXPeriments_01_20.csv"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(PARENT))
sys.path.insert(0, str(ORIGINAL / "ew_source"))
import common as wave
import project_features as project
from leg_fib import c_targets

PROTOCOL_SHA = "8f4f49abea2edd2a7b41c6162956d3d92df0b7bf4b113a8b303d8ed4ba016e38"
WAVE_SHA = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
CONTEXT_SHA = "b7b13ae2b2b3107bafd20747fe34581cea30d4c2c41451600e997f9ae24e89aa"
REGISTRY_SHA = "15fc6d2cf2008058ecce6e450f20ed865b99eb88ab86f7e19dbb0a3e9945adad"
EW_PINS = {
    "leg_fib.py": "dd9dcf34c3070f64524f54a587e335a83784f08b173d8f2cf79368ff5ea3b42c",
    "pivot_inventory.py": "0a039ed522368cfc1bcc63548c3c4710db1eeba163c3c03de0d000dbce5f7188",
}
MARKETS, FRAMES = ("EURUSD", "USTech"), (5, 15)
KEY = ["date_id", "t", "side"]
CLOCK_KEY = KEY[:2]
STATES = ("unsupported", "missing_bar", "ambiguous_pivot", "formation_bar", "expired",
          "missing_adr14", "short_leg", "active")
ROSTER = ("state", "p0_i", "a_i", "b_i", "confirmed_i", "p0", "a", "b", "sign",
          "confirm_px", "confirm_width", "close_bid", "previous_bid", "second_prev_bid")
GRID = ("exact", "shift_plus", "shift_minus", "near", "round", "origin_scale", "learned")
PROJECT = tuple("project_"+n for n in project.MOMENTUM)
CONTEXT_FIELDS = ["adx14", "adx14_change", "volatility_20", "variance_ratio_63_5", "effective_bars_20",
                  "path_location_20_20", "log_volatility_10_63", "path_efficiency_20"]
PRICE = ["side", "time_frac", "left_min", "spread_bps", "cost_bps", "return15", "return60", "vol15", "vol60",
         "bar_return", "bar_location", "eff15", "eff60", "compression", "location60", "coverage", *PROJECT,
         *CONTEXT_FIELDS]
GEOMETRY = ["side_aligned", "size_adr", "swing_age", "first_span_bars", "last_span_bars", "b_depth",
            "position", "change_one", "change_two"]
SMOOTH = [f"smooth_{k}" for k in range(12)]
GRID_FEATURES = [f"grid_{k}" for k in range(12)]
E = [f"r{i}" for i in range(6)]
TOLERANCE = .04


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pin(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Source bytes changed: {path}")
    return path


def seal(name, paths, **extra):
    obj = {"files": {str(k): digest(ROOT/k) for k in paths}, **extra, "utc": now()}
    with (ROOT/name).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def verify(name):
    obj = read(ROOT/name)
    for path, sha in obj["files"].items():
        pin(ROOT/path, sha)
    return obj


def write(name, frame):
    path = ROOT/name
    if path.exists():
        raise FileExistsError(path)
    tmp = ROOT/(name+".partial")
    if name.endswith(".csv"):
        frame.to_csv(tmp, index=False)
    else:
        frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.rename(path)


def load(path, **kwargs):
    return pd.read_parquet(path, use_threads=False, **kwargs)


def register():
    a = [pin(ROOT/"PROTOCOL.md", PROTOCOL_SHA), ROOT/"fibonacci_data.py",
         pin(WAVE/"DELIVERY.json", WAVE_SHA), pin(REGISTRY, REGISTRY_SHA),
         pin(wave.OLD/"DELIVERY.json", wave.BASE_SHA), pin(wave.EARLY/"DELIVERY.json", wave.EARLY_SHA),
         pin(CONTEXT/"DELIVERY.json", CONTEXT_SHA), PARENT/"project_features.py",
         PARENT/"BRIEF.md", ORIGINAL/"SOURCES.json"]
    source = read(PARENT/"EW_NATIVE_SOURCE.json")
    rel = DEFAULTS.relative_to(PARENT/"shared_ew_source").as_posix()
    a.append(pin(DEFAULTS, source["files"][rel]))
    assert {0.382, 0.618, 1.618}.issubset(read(DEFAULTS)["extension_ratios"])
    for code, sha in EW_PINS.items():
        a.append(pin(ORIGINAL/"ew_source"/code, sha))
    for m in MARKETS:
        for frame in FRAMES:
            name = f"{m}_{frame}.parquet"
            a.append(pin(CONTEXT/name, read(CONTEXT/"DELIVERY.json")["files"][name]))
            a.append(wave.bound(wave.EARLY, f"FEATURES_{name}"))
    project.manifest()
    seal("REGISTRATION.json", [p.name if p.parent == ROOT else p for p in a],
         source_anchors="archived radius-two wick convention and supplied Decimal c_targets",
         new_forward_joins=0, reserve="2022-01-01")


@njit
def causal_day(bars, n, adr):
    out = np.full((n, len(ROSTER)), np.nan)
    idx = np.full(3, -1, np.int64)
    values = np.zeros(3)
    sides = np.zeros(3, np.int64)
    have, confirmed = 0, -1
    confirm_px, confirm_width = np.nan, np.nan
    for k in range(n):
        r = out[k]
        r[0] = 0
        if not np.isfinite(bars[k, 0]):
            have, confirmed = 0, -1
            r[0] = 1
            continue
        if k >= 4 and np.isfinite(bars[k-4:k+1, 0]).all():
            high, low = bars[k-4:k+1, 1], bars[k-4:k+1, 2]
            hi = high[2] == np.max(high)
            lo = low[2] == np.min(low)
            if (hi and lo) or (hi and (high == high[2]).sum() > 1) or (lo and (low == low[2]).sum() > 1):
                have, confirmed = 0, -1
                r[0] = 2
                continue
            if hi or lo:
                s = 1 if hi else -1
                level = high[2] if hi else low[2]
                changed = False
                if have and s == sides[have-1]:
                    if s*(level-values[have-1]) > 0:
                        pos = have-1
                        changed = True
                else:
                    if have < 3:
                        pos = have
                        have += 1
                    else:
                        idx[0], idx[1] = idx[1], idx[2]
                        values[0], values[1] = values[1], values[2]
                        sides[0], sides[1] = sides[1], sides[2]
                        pos = 2
                    changed = True
                if changed:
                    idx[pos], values[pos], sides[pos] = k-2, level, s
                    confirmed, confirm_px, confirm_width = k, bars[k, 3], high.max()-low.min()
        if have < 3:
            continue
        p0, a, b = values
        direction = 1 if a > p0 else -1
        if direction != sides[1] or not (min(p0, a) < b < max(p0, a)):
            continue
        r[1:14] = (float(idx[0]), float(idx[1]), float(idx[2]), float(confirmed),
                   p0, a, b, float(direction), confirm_px, confirm_width,
                   bars[k, 3], bars[k-1, 3], bars[k-2, 3])
        if k == confirmed:
            r[0] = 3
        elif k-confirmed > 12:
            r[0] = 4
        elif not np.isfinite(adr) or adr <= 0:
            r[0] = 5
        elif abs(a-p0) < .10*adr:
            r[0] = 6
        else:
            r[0] = 7
    return out


def stamp(m):
    return pd.to_datetime(int(m), unit="m", utc=True).isoformat()


def basis_table(base, frame, is_fx):
    one = base[base.state.eq(7)].drop_duplicates("confirm_minute")
    rows = []
    fmt = (lambda v: f"{v:.5f}") if is_fx else (lambda v: f"{v:.3f}")
    for r in one.itertuples(index=False):
        points = []
        for i, price, sign in ((r.p0_i, r.p0, -r.sign), (r.a_i, r.a, r.sign), (r.b_i, r.b, -r.sign)):
            end = int(r.open_minute + frame*(1+i))
            points.append([end//frame, stamp(end), fmt(price), "H" if sign > 0 else "L"])
            assert abs(float(fmt(price))-price) < 1e-8
        obj = c_targets(points)
        assert [x["ratio"] for x in obj["targets"]] == ["0.618", "1", "1.236"]
        x0, a, b = [Fraction(p[2]) for p in points]
        span = abs(a-x0)
        sign = int(r.sign)
        candles = [a-sign*span*Fraction("0.382"), a-sign*span*Fraction("0.618"),
                   *[Fraction(t["price"]) for t in obj["targets"]], b+sign*span*Fraction("1.618")]
        rib = {f"r{i}": float(sign*(x-b)/span) for i, x in enumerate(candles)}
        rows.append({"confirm_minute": r.confirm_minute, "basis_id": obj["physical_basis_id"],
                     "basis_date": r.date_id, **rib, **{f"level_px_{i}": float(x) for i, x in enumerate(candles)}})
    return pd.DataFrame(rows)


def feature_cell(market, frame, blocks, tape_sha):
    base = pd.concat(blocks, ignore_index=True)
    assert not base.duplicated(CLOCK_KEY).any()
    tag = f"{market}_{frame}"
    basis = basis_table(base, frame, market in wave.source.FX)
    active = base[base.state.eq(7)].merge(basis, on="confirm_minute", validate="many_to_one")
    assert active.confirm_minute.lt(active.decision_minute).all()
    active["span"] = (active.a-active.p0).abs()
    active["b_depth"] = active.sign*(active.a-active.b)/active.span
    for key, close in (("position", "close_bid"), ("previous_position", "previous_bid"),
                       ("second_position", "second_prev_bid")):
        active[key] = active.sign*(active[close]-active.b)/active.span
    active["change_one"] = active.position-active.previous_position
    active["change_two"] = active.position-active.second_position
    active["size_adr"] = active.span/active.adr14
    active["swing_age"] = (active.decision_minute-active.confirm_minute)/frame
    active["first_span_bars"] = active.a_i-active.p0_i
    active["last_span_bars"] = active.b_i-active.a_i
    active["alternate_origin"] = active.sign*(active.confirm_px-active.b)/active.span
    active["alternate_scale"] = active.confirm_width/active.span

    ext = wave.bound(wave.EARLY, f"FEATURES_{tag}.parquet")
    cols = [n for n in PRICE if n not in PROJECT+tuple(CONTEXT_FIELDS)]
    inherited = load(ext, columns=list(dict.fromkeys(KEY + cols + ["seen"])))
    panel = active.merge(inherited, on=CLOCK_KEY, how="left", validate="one_to_many")
    panel = panel.sort_values(["date_id", "t", "side"], ascending=[True, True, False]).reset_index(drop=True)
    assert len(panel) == 2*len(active) and panel.seen.all() and panel.side.isin([1,-1]).all()
    panel["side_aligned"] = panel.side * panel.sign
    look, support = project.lookup(market, frame, panel.decision_minute.to_numpy("int64"), panel.side.to_numpy())
    look.columns = list(PROJECT)
    panel = pd.concat((panel, look), axis=1)
    panel["project_match"] = support
    binder = read(CONTEXT/"DELIVERY.json")
    name = f"{tag}.parquet"
    context = load(pin(CONTEXT/name, binder["files"][name]), columns=["utc_minute", "date_id", *CONTEXT_FIELDS])
    panel = panel.merge(context, left_on=["decision_minute", "date_id"], right_on=["utc_minute", "date_id"],
                        how="left", validate="many_to_one")
    panel["context_match"] = panel.utc_minute.notna()
    names = [f"ROSTER_{tag}.parquet", f"FEATURES_{tag}.parquet", f"BASIS_{tag}.parquet"]
    write(names[0], base[["date_id", "t", "year", "decision_minute", "state"]])
    write(names[1], panel)
    write(names[2], basis)
    seal(f"FEATURES_{tag}.json", names, planned=len(base), active_clock_count=len(active), unique_bases=len(basis),
         safe_tape=tape_sha, last_utc=int(panel.decision_minute.max()))
    print(market, frame, len(base), "clocks", len(active), "active", len(basis), "bases", flush=True)


def make_features(market):
    verify("REGISTRATION.json")
    schedule = wave.days(market).query("admitted").sort_values("date_id")
    raw = wave.source.Tape(market)
    assert raw.receipt["latest_decoded_normalized_minute"] < "2022-01-01"
    chunks = {frame: [] for frame in FRAMES}
    for day in schedule.itertuples(index=False):
        a, _ = wave.source.market_day(raw, day.open_minute, day.close_minute)
        for frame in FRAMES:
            bars = wave.source.native(a, frame)
            n = (len(a)-3)//frame
            f = pd.DataFrame(causal_day(bars, n, day.adr), columns=ROSTER)
            f["t"] = np.arange(1, n+1, dtype="int16")*frame
            f["date_id"] = np.int32(day.date_id)
            f["year"] = np.int16(day.year)
            f["adr14"] = day.adr
            f["open_minute"] = day.open_minute
            f["decision_minute"] = day.open_minute+f.t.to_numpy("int64")
            f["mature_minute"] = np.minimum(f.decision_minute+60, day.close_minute-1)+1
            f["confirm_minute"] = day.open_minute+(1+f.confirmed_i)*frame
            f["state"] = f.state.astype("int8")
            chunks[frame].append(f)
    for frame in FRAMES:
        feature_cell(market, frame, chunks[frame], raw.receipt)


def levels(f, arm, shifts=None):
    exact = f[E].to_numpy()
    if arm == "exact":
        return exact
    if arm == "shift_plus":
        return exact+1/16
    if arm == "shift_minus":
        return exact-1/16
    if arm == "near":
        return exact+np.array([.03,-.03,.03,-.03,.03,-.03])
    if arm == "round":
        return np.column_stack((f.b_depth.to_numpy()[:, None]-np.array([.375,.625]),
                                np.broadcast_to(np.array([.625,1.,1.25,1.625]), (len(f),4))))
    if arm == "origin_scale":
        scale = f.alternate_scale.to_numpy()[:, None]
        return np.column_stack((f.b_depth.to_numpy()[:, None]-scale*np.array([.382,.618]),
                                f.alternate_origin.to_numpy()[:, None]+scale*np.array([.618,1.,1.236,1.618])))
    if arm == "learned":
        return exact+np.asarray(shifts)
    raise ValueError(arm)


def visit_flags(f, locations):
    current = abs(f.position.to_numpy()[:, None]-locations)
    before = abs(f.previous_position.to_numpy()[:, None]-locations)
    events = (current <= TOLERANCE+1e-10) & (before > TOLERANCE+1e-10)
    bases = f.confirm_minute.to_numpy()
    for k in range(events.shape[1]):
        reached = np.flatnonzero(events[:, k])
        _, first = np.unique(bases[reached], return_index=True)
        events[reached, k] = False
        events[reached[first], k] = True
    return events


def common_visits(f):
    masks = {arm: visit_flags(f, levels(f, arm)) for arm in GRID[:3]}
    return np.logical_or.reduce([v.any(axis=1) for v in masks.values()])


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["register"]:
            register()
        case ["features", market] if market in MARKETS:
            make_features(market)
        case _:
            raise ValueError("Use register or features MARKET")
