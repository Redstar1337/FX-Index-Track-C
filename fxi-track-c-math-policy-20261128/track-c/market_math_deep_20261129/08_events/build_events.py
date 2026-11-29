"""Calendar custody, exact as-of prefixes and phase-separated FOMC outcome paths."""

import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parent
WAVE = ROOT.parent.parent / "market_math_wave1_20261129"
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(WAVE))

import common as c
import numpy as np
import pandas as pd
import project_features as archive
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

FED = c.EV / "fxi-owner-replay-and-fed-calendar-20261128/track-b"
FED_PIN = "4e95a84b6bbb8241e884c6cd18d477b14eac89ed68d66341428115295324445d"
WAVE_PIN = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
PROTOCOL = "c4e3c2517f5637c3896a5814ef9437d877b152820a364af54ac550323d2b48d0"
ARCHIVE_READER = "9e3f9b3fd0801c53e1263782b220602e5cae6569e0c9805b8ba7e0ad084f6a6a"
MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
GEOMETRIES = {"pre_05": (0, 5), "pre_20": (0, 20), "post_05": (5, 5), "post_20": (5, 20), "opening_20": (5, 20)}
EVENT_GEOMETRIES = tuple(g for g in GEOMETRIES if g != "opening_20")
KEY = ["market", "date", "geometry"]
CLOSED = {"documented_closed", "exchange_cash_closed"}
PRICE = (
    "return1", "return3", "return5", "return15", "return30", "volatility", "past_range", "distance_up", "distance_down",
    "spread", "after_release", "body_from_start", "time_after_open",
)
MOMENTUM = tuple(archive.MOMENTUM)
GAP = ("gap_signed", "gap_abs")
FIT_START = "2013-01-01"
GATE_START = "2017-01-01"
FORWARD_START = "2018-01-01"
LAST = "2021-12-20"


def minute(x):
    return int(pd.Timestamp(x, tz="UTC").timestamp() // 60)


CUT_FIT = minute("2016-12-17")
CUT_GATE = minute("2017-12-17")
CUT_DATA = minute("2021-12-21")


def phase(t, u):
    if CUT_FIT > u >= t and t >= minute(FIT_START):
        return "fit"
    if CUT_GATE > u >= t and t >= minute(GATE_START):
        return "gate"
    if CUT_DATA > u >= t and t >= minute(FORWARD_START):
        return "forward"
    return "purged"


def write_json(name, obj):
    c.save(ROOT / name, obj)


def write_table(name, frame):
    if name.endswith(".csv"):
        c.save_csv(ROOT / name, frame)
    else:
        c.save_frame(ROOT / name, frame)


def verify(name):
    lock = c.load(ROOT / name)
    assert all(c.digest(ROOT / name) == digest for name, digest in lock["files"].items()), name
    return lock


def seal(name, files, **extra):
    obj = {"files": {k: c.digest(ROOT / k) for k in files}, **extra}
    if (ROOT / name).exists():
        old = verify(name)
        old.pop("utc")
        assert obj == old
    else:
        write_json(name, {**obj, "utc": c.utc()})


def calendar():
    assert c.digest(FED / "DELIVERY.json") == FED_PIN
    delivery = c.load(FED / "DELIVERY.json")["artifact_sha256"]
    names = ("CALENDAR_AND_EXCEPTIONS.csv", "FROZEN_EVENT_CONTROL_DATES.csv")
    assert all(c.digest(FED / name) == delivery[name] for name in names)
    cal, matches = (pd.read_csv(FED / f) for f in names)
    assert cal.date.is_unique and matches.event_date.is_unique and matches.control_date.is_unique
    assert set(matches.event_date).isdisjoint(matches.control_date)
    assert matches.groupby("phase").size().to_dict() == {"forward": 31, "prior": 39}
    held = cal.set_index("date")
    ev = held.loc[matches.event_date]
    ctl = held.loc[matches.control_date]
    assert ev.scheduled_clock_et.eq("14:00").all() and ev.gate_role.eq("scheduled").all()
    assert ev.later_today_planned.all() and ev.later_today_inside_cash.all() and ev.same_day_schedule_revision_notice.isna().all()
    assert ctl.control_time_admitted.all() and ctl.gate_role.eq("ordinary_candidate").all()
    assert (ev.year.to_numpy() == ctl.year.to_numpy()).all() and (ev.weekday.to_numpy() == ctl.weekday.to_numpy()).all()
    assert (ev.new_york_offset_minutes.to_numpy() == ctl.new_york_offset_minutes.to_numpy()).all()
    assert matches.control_minus_event_days.abs().eq(7).all()
    gates = pd.to_datetime(cal.decision_utc, utc=True).astype("int64") // (60 * 10**9)
    assert np.array_equal(cal.statement_utc_minute.to_numpy() - gates.to_numpy(), np.full(len(cal), 255))
    plan = pd.to_datetime(ev.annual_plan_public_by_et, format="mixed", utc=True)
    gates_ev = pd.to_datetime(ev.decision_utc, utc=True)
    assert (plan < gates_ev).all()
    cal["availability_minute"] = gates
    return cal, matches


def register():
    assert c.digest(ROOT / "PROTOCOL.md") == PROTOCOL
    assert c.digest(WAVE / "DELIVERY.json") == WAVE_PIN
    assert c.digest(ROOT.parent / "project_features.py") == ARCHIVE_READER
    cal, matches = calendar()
    seal(
        "REGISTRATION.json", ("PROTOCOL.md", "build_events.py", "model_events.py", "score_events.py"),
        dated_calendar_sha256=FED_PIN, previous_wave_sha256=WAVE_PIN, momentum_reader_sha256=ARCHIVE_READER,
        calendar_roles={k: int(v) for k, v in cal.gate_role.value_counts().items()}, physical_pairs=len(matches),
        forward_values_joined=0,
    )


def scheduled_markets(market):
    s = c.days(market)
    date = s.loc[~s.calendar_status.isin(CLOSED), [
        "session", "open_minute", "close_minute", "admitted", "calendar_status",
    ]].copy()
    for key in ("open_minute", "close_minute", "admitted"):
        date["previous_" + key] = date[key].shift()
    return date.set_index("session")


def paired(tape, minutes, kind="close"):
    times = np.atleast_1d(np.asarray(minutes, dtype=np.int64))
    assert np.all(times < CUT_DATA)
    ix = tape.index.get_indexer(times * 60_000)
    safe = ix.clip(0)
    good = (ix >= 0) & tape.valid[safe]
    if tape.market not in c.source.FX:
        good &= tape.x["ask_open"][safe] > tape.x["bid_open"][safe]
    quotes = np.column_stack((tape.x[f"bid_{kind}"][safe], tape.x[f"ask_{kind}"][safe]))
    quotes[~good] = np.nan
    return quotes


def gap_state(tape, day):
    if day is None or not day.admitted:
        return np.nan, "current_schedule_unresolved", -1, -1
    if not (day.previous_admitted is True or day.previous_admitted == True) or not np.isfinite(day.previous_close_minute):
        return np.nan, "preceding_schedule_unresolved", day.open_minute, -1
    start, end = int(day.open_minute), int(day.previous_close_minute)
    assert end <= start
    prev = paired(tape, [end - 1]).mean()
    nxt = paired(tape, [start], "open").mean()
    if not np.isfinite(prev):
        return np.nan, "preceding_close_missing", start, end
    if not np.isfinite(nxt):
        return np.nan, "opening_quote_missing", start, end
    return float(1e4 * np.log(nxt / prev)), "observed", start, end


def features(raw, first_move, time_after_open):
    m = raw.mean(axis=1)
    mlog = 1e4 * np.log(m)
    a = mlog[-1]
    f = {}
    for step in (1, 3, 5, 15, 30):
        p = mlog[-step - 1:]
        f[f"return{step}"] = float(a - p[0]) if len(p) > step and np.isfinite(p).all() else np.nan
    if np.isfinite(mlog).all() and len(mlog) > 1:
        low, high = mlog.min(), mlog.max()
        f.update({"volatility": np.linalg.norm(np.diff(mlog)), "past_range": high - low,
                  "distance_up": high - a, "distance_down": a - low})
    else:
        f.update(dict.fromkeys(("volatility", "past_range", "distance_up", "distance_down"), np.nan))
    f["spread"] = float(1e4 * (raw[-1, 1] - raw[-1, 0]) / m[-1]) if np.isfinite(m[-1]) else np.nan
    f["after_release"] = first_move
    f["body_from_start"] = float(a - mlog[0]) if np.isfinite(a) and np.isfinite(mlog[0]) else np.nan
    f["time_after_open"] = time_after_open
    f["feature_support"] = bool(len(raw) >= 5 and np.isfinite(raw[-5:]).all())
    f["anchor_mid"] = m[-1]
    f["observed_prefix_minutes"] = int(np.isfinite(m).sum())
    return f


def market_features(tape, market, cal):
    sessions = scheduled_markets(market)
    s = {r.Index: r for r in sessions.itertuples(index=True)}
    rows = []
    for day in cal.itertuples(index=False):
        grid = s.get(day.date)
        statement = int(day.statement_utc_minute)
        event_clock = getattr(day, f"session_{market}") == "open_through_1425"
        gap, gap_support, gap_known, previous_close = gap_state(tape, grid)
        admitted = grid is not None and grid.admitted
        if admitted and event_clock:
            full = paired(tape, np.arange(statement - 31, statement + 5))
        else:
            full = np.full((36, 2), np.nan)
        first = full[30:]
        initial = float(1e4 * np.log(first[-1].mean() / first[0].mean())) if np.isfinite(first).all() else np.nan
        parts = {0: full[:31], 5: full[5:]}
        for geo, (offset, horizon) in GEOMETRIES.items():
            opening = geo == "opening_20"
            valid = admitted and (opening or event_clock)
            if opening:
                t = int(grid.open_minute) + 5 if admitted else -1
                allowed = valid and t + horizon <= grid.close_minute
                raw = paired(tape, np.arange(t - 5, t)) if allowed and t >= minute(FIT_START) else np.full((5, 2), np.nan)
                first_move = np.nan
            else:
                t = statement + offset
                allowed = valid and t + horizon <= grid.close_minute and t - 31 >= grid.open_minute
                raw = parts[offset] if allowed else np.full((31, 2), np.nan)
                first_move = initial if offset == 5 else np.nan
            elapsed = t - grid.open_minute if allowed else np.nan
            point = t + horizon if t >= 0 else -1
            role = phase(t, point) if t >= 0 else phase(statement, statement + 25)
            prefix = features(raw, first_move, elapsed)
            rows.append({
                "market": market, "date": day.date, "year": int(day.year), "geometry": geo, "part": role,
                "forecast_minute": t, "label_maturity": point, "day_statement_minute": statement,
                "scheduled": int(day.gate_role == "scheduled"), "event_asof_minute": int(day.availability_minute),
                "max_feature_minute": t - 1 if allowed else -1, "clock_allowed": bool(allowed),
                "calendar_status": grid.calendar_status if grid is not None else "not_on_expected_roster",
                "gap_signed": float(gap), "gap_abs": abs(gap), "gap_source": gap_support,
                "opening_quote_minute": gap_known, "previous_session_close_minute": previous_close, **prefix,
            })
    frame = pd.DataFrame(rows)
    clock_features = frame.geometry.ne("opening_20") & frame.forecast_minute.ge(minute(FIT_START))
    momentum_t = frame.loc[clock_features, "forecast_minute"].to_numpy(np.int64)
    found, close_match = archive.lookup(market, 5, momentum_t, side=1, fields=MOMENTUM)
    for k in MOMENTUM:
        frame.loc[clock_features, k] = found[k].to_numpy()
    frame["project_clock_match"] = False
    frame.loc[clock_features, "project_clock_match"] = close_match
    assert (frame.loc[clock_features, "event_asof_minute"] < frame.loc[clock_features, "forecast_minute"]).all()
    valid_gap = frame.gap_source.eq("observed") & frame.forecast_minute.ge(0)
    assert (frame.loc[valid_gap, "opening_quote_minute"] < frame.loc[valid_gap, "forecast_minute"]).all()
    assert (frame.loc[valid_gap, "previous_session_close_minute"] <= frame.loc[valid_gap, "opening_quote_minute"]).all()
    _, _, _, proof, _ = archive.tape(market, 5)
    return frame, {"paired_source": tape.receipt, "momentum_tape_seal_sha256": proof}


def covariate_matches(cal, frozen, prefixes):
    price = prefixes.query("market=='USTech' and geometry=='pre_05'").set_index("date")
    f = price[["volatility", "spread", "distance_up", "distance_down"]].copy()
    distance = np.minimum(f.distance_up, f.distance_down)
    x = pd.DataFrame({"vol": np.log1p(f.volatility), "spread": np.log1p(f.spread), "distance": np.log1p(distance)})
    ordinary = cal.loc[cal.control_time_admitted].set_index("date")
    basis = x.loc[x.index.isin(ordinary.index) & price.part.eq("fit")].dropna()
    scale = basis.quantile(.75) - basis.quantile(.25)
    assert (scale > 0).all()
    z = ((x - basis.median()) / scale).dropna()
    ordinary = ordinary.loc[ordinary.index.isin(z.index)].copy()
    ordinary["timestamp"] = pd.to_datetime(ordinary.index)
    used, selected = set(), []
    for event in frozen.sort_values("event_date").itertuples(index=False):
        date = event.event_date
        o = ordinary.loc[ordinary.year.eq(event.year) & ordinary.weekday.eq(event.weekday)
                         & ordinary.new_york_offset_minutes.eq(event.same_ny_offset_minutes)].copy()
        o["relative_days"] = (o.timestamp - pd.Timestamp(date)).dt.days
        o["d"] = o.relative_days.abs()
        admitted = o[o.d.le(42)]
        free = admitted.loc[~admitted.index.isin(used)]
        out = {"event_date": date, "frozen_control_date": event.control_date, "phase": event.phase, "year": event.year,
               "event_week": event.event_week, "known_balance_candidates": len(admitted), "unused_candidates": len(free)}
        if date in z.index and len(free):
            differences = (z.loc[free.index] - z.loc[date]).abs()
            distances = differences.sum(axis=1)
            relative = free.relative_days
            ctrl = min(free.index, key=lambda k: (distances[k], abs(relative[k]), relative[k] > 0, k))
            used.add(ctrl)
            out.update({"control_date": ctrl, "status": "matched",
                        "balance_distance": distances[ctrl], "control_minus_event_days": int(relative[ctrl]),
                        **{f"abs_standardized_{name}": val for name, val in differences.loc[ctrl].items()}})
        else:
            out.update({"status": "missing_event_prefix" if date not in z.index else "no_unreused_control", "control_date": None})
        if date in z.index and event.control_date in z.index:
            old = (z.loc[event.control_date] - z.loc[date]).abs()
            out["frozen_balance_distance"] = old.sum()
        selected.append(out)
    return pd.DataFrame(selected), {k: float(v) for k, v in scale.items()}


def extract_path(tape, row):
    if not row.clock_allowed:
        return {"target_state": "calendar_unavailable", "known_path_minutes": 0}
    path = paired(tape, np.arange(row.forecast_minute - 1, row.label_maturity)).mean(axis=1)
    observed = int(np.isfinite(path).sum())
    if observed != len(path):
        return {"target_state": "missing_or_invalid_minute", "known_path_minutes": observed}
    moves = 1e4 * np.log(path / path[0])
    return {
        "target_state": "resolved", "known_path_minutes": observed, "range_bps": float(np.ptp(moves)),
        "terminal_bps": float(moves[-1]), "low_bps": float(moves.min()), "high_bps": float(moves.max()),
        "path_bps": moves.tolist(), "anchor_mid_outcome": float(path[0]), "terminal_mid": float(path[-1]),
    }


def settle(tape, rows, allowed_phases):
    assert set(rows.part) <= set(allowed_phases)
    results = []
    for row in rows.itertuples(index=False):
        assert row.label_maturity < CUT_DATA
        if row.part == "fit":
            assert row.label_maturity < CUT_FIT
        if row.part == "gate":
            assert row.label_maturity < CUT_GATE
        if row.part == "forward":
            assert row.forecast_minute >= minute(FORWARD_START) or not row.clock_allowed
        results.append({
            **{k: getattr(row, k) for k in (*KEY, "part", "year", "scheduled", "forecast_minute", "label_maturity")},
            **extract_path(tape, row),
        })
    return pd.DataFrame(results)


def prepare():
    verify("REGISTRATION.json")
    cal, matches = calendar()
    roster = cal.loc[cal.date.le(LAST) & (cal.control_time_admitted | cal.gate_role.eq("scheduled"))]
    proofs, inputs, labels = {}, [], []
    for market in MARKETS:
        tape = c.source.Tape(market)
        f, proof = market_features(tape, market, roster)
        assert not f.duplicated(KEY).any()
        inputs.append(f)
        labels.append(settle(tape, f.loc[f.part.isin(("fit", "gate"))], ("fit", "gate")))
        proofs[market] = proof
        print("prefixes and earlier outcomes", market, len(f), flush=True)
        del tape
    frame = pd.concat(inputs, ignore_index=True)
    early = pd.concat(labels, ignore_index=True)
    matched, scale = covariate_matches(cal, matches, frame)
    assert (frame.loc[frame.part.eq("forward"), "label_maturity"] < CUT_DATA).all()
    write_table("PREFIX.parquet", frame)
    write_table("EARLY_PATHS.parquet", early)
    write_table("CALENDAR_MATCHES.csv", matches)
    write_table("BALANCED_MATCHES.csv", matched)
    write_json("DATA_SOURCES.json", {"market_proof": proofs, "earlier_ordinary_robust_balance_scale": scale,
                                     "feature_axis": {"price": PRICE, "project_momentum": MOMENTUM, "gap": GAP},
                                     "forward_target_rows_constructed": 0})
    seal("PREFIX_LOCK.json", ("PREFIX.parquet", "EARLY_PATHS.parquet", "CALENDAR_MATCHES.csv",
                              "BALANCED_MATCHES.csv", "DATA_SOURCES.json", "REGISTRATION.json"),
         original_physical_pairs=len(matches), alternatives_matched=int(matched.status.eq("matched").sum()))


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register()
    else:
        prepare()
