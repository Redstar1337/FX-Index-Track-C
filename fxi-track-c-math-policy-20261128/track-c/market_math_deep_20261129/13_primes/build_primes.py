"""Source-bound 5m risk sets for two causal episode origins."""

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
PROTOCOL = "0e99eabe1421923f9cf23d8feed1f583dc90cdd3b728134f5b6dc0df090e7398"
INITIAL = "bd3948059b89b8e86fd00c98e320616ed9925bc5bc22bd562d5d27e86efe403f"
WAVE_PIN = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
ARCHIVE_PIN = "9e3f9b3fd0801c53e1263782b220602e5cae6569e0c9805b8ba7e0ad084f6a6a"
MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
ORIGINS = ("scheduled_0935", "opening_range_break")
TICK = 5
MAX_AGE = 63
EARLY_RANGE_LENGTH = 30
LAST_BREAK_MINUTE = 120
NY_MINUTES = 390
WIDTH_QUANTILE = .6
CALIBRATION_MINUTES = 120
MOMENTUM = tuple(archive.MOMENTUM)
TIME = ("ny_elapsed", "weekday")
PRICE = (
    "return1", "return5", "return15", "return30", "volatility5", "volatility30", "past_range30",
    "spread_bps", "move_from_anchor", "remaining_near", "remaining_far", "max_seen_from_anchor", "min_seen_from_anchor",
    "breakout_distance", "opening_range_bps",
)
KEY = ["market", "date_id", "origin", "age"]


def minute(text):
    return int(pd.Timestamp(text, tz="UTC").timestamp() // 60)


FIT_START = minute("2013-01-01")
GATE_START = minute("2017-01-01")
FORWARD_START = minute("2018-01-01")
FIT_CUT = minute("2016-12-17")
GATE_CUT = minute("2017-12-17")
CUT = minute("2021-12-21")


def save(name, data):
    c.save(ROOT / name, data)


def table(name, data):
    if name.endswith(".csv"):
        c.save_csv(ROOT / name, data)
    else:
        c.save_frame(ROOT / name, data)


def verify(name):
    receipt = c.load(ROOT / name)
    for filename, wanted in receipt["files"].items():
        assert c.digest(ROOT / filename) == wanted, filename
    return receipt


def seal(name, files, **extra):
    report = {"files": {k: c.digest(ROOT / k) for k in files}, **extra}
    if (ROOT / name).exists():
        earlier = verify(name)
        earlier.pop("utc")
        assert report == earlier, name
    else:
        save(name, {**report, "utc": c.utc()})


def registration():
    assert c.digest(ROOT / "PROTOCOL.md") == PROTOCOL
    assert c.digest(ROOT / "PROTOCOL_INITIAL.md") == INITIAL
    assert c.digest(WAVE / "DELIVERY.json") == WAVE_PIN
    assert c.digest(ROOT.parent / "project_features.py") == ARCHIVE_PIN
    seal("REGISTRATION.json", ("PROTOCOL.md", "PROTOCOL_INITIAL.md", "build_primes.py"),
         phase="panel construction", baseline_wave_sha256=WAVE_PIN, project_reader_sha256=ARCHIVE_PIN,
         forward_outcomes_grated=0)


def clocks(market):
    sessions = c.days(market).copy()
    open_local = pd.DatetimeIndex(pd.to_datetime(sessions.session) + pd.Timedelta(hours=9, minutes=30)).tz_localize("America/New_York")
    open_minutes = open_local.tz_convert("UTC").asi8 // (60 * 10**9)
    sessions["ny_start"] = open_minutes
    sessions["ny_end"] = open_minutes + NY_MINUTES
    sessions["clock_supported"] = sessions.admitted & sessions.open_minute.le(open_minutes) & sessions.close_minute.ge(open_minutes + NY_MINUTES)
    sessions["weekday"] = open_local.weekday
    assert sessions.session.is_unique
    return sessions


def exact_quotes(tape, stamps):
    t = np.asarray(stamps, dtype=np.int64)
    assert (t < CUT).all()
    loc = tape.index.get_indexer(t * 60_000)
    good = (loc >= 0) & tape.valid[loc.clip(0)]
    ix = loc.clip(0)
    if tape.market not in c.source.FX:
        good &= tape.x["ask_open"][ix] > tape.x["bid_open"][ix]
    q = np.column_stack((tape.x["bid_close"][ix], tape.x["ask_close"][ix]))
    q[~good] = np.nan
    return q


def calibrate(tape, roster):
    stats = []
    for row in roster.itertuples(index=False):
        start = int(row.ny_start)
        if not row.clock_supported or start < FIT_START or start + TICK + CALIBRATION_MINUTES >= FIT_CUT:
            continue
        mid = exact_quotes(tape, np.arange(start, start + TICK + CALIBRATION_MINUTES)).mean(axis=1)
        if not np.isfinite(mid).all():
            continue
        excursion = 1e4 * np.max(np.abs(np.log(mid[TICK:] / mid[TICK - 1])))
        stats.append({"market": tape.market, "date_id": int(row.date_id), "t": start + TICK,
                      "mature": start + TICK + CALIBRATION_MINUTES, "max_move_bps": float(excursion)})
    g = pd.DataFrame(stats)
    assert len(g) > 250 and g.mature.max() < FIT_CUT
    value = float(g.max_move_bps.quantile(WIDTH_QUANTILE))
    assert value > 0
    return value, g


def origin_times(mid):
    fixed = ("ready", TICK, np.nan, np.nan)
    if not np.isfinite(mid[:TICK]).all():
        fixed = ("first_bar_missing", -1, np.nan, np.nan)
    pre = mid[:EARLY_RANGE_LENGTH]
    if not np.isfinite(pre).all():
        return (fixed, ("initial_range_missing", -1, np.nan, np.nan))
    lo, hi = pre.min(), pre.max()
    broke = ("no_break_before_1130", -1, lo, hi)
    for t in range(EARLY_RANGE_LENGTH + TICK, LAST_BREAK_MINUTE + 1, TICK):
        bar = mid[t - TICK:t]
        if not np.isfinite(bar).all():
            broke = ("first_break_unresolved_missing_prefix", -1, lo, hi)
            break
        if bar[-1] < lo or bar[-1] > hi:
            broke = ("ready", t, lo, hi)
            break
    return (fixed, broke)


def lag(a, n=1):
    return np.concatenate((np.full(n, np.nan), a[:-n]))


def rolling(a, n, func):
    return getattr(pd.Series(a).rolling(n, min_periods=n), func)().to_numpy()


def market_features(quote):
    m = quote.mean(axis=1)
    price = 1e4 * np.log(m)
    one = price - lag(price)
    out = {}
    for width in (1, 5, 15, 30):
        observed_window = rolling(np.isfinite(price).astype(float), width + 1, "sum")
        out[f"return{width}"] = np.where(observed_window == width + 1, price - lag(price, width), np.nan)
    for width in (5, 30):
        out[f"volatility{width}"] = np.sqrt(rolling(one**2, width, "sum"))
    out["past_range30"] = rolling(price, 30, "max") - rolling(price, 30, "min")
    out["spread_bps"] = 1e4 * (quote[:, 1] - quote[:, 0]) / m
    return out


def part(t, u):
    if FIT_START <= t <= u < FIT_CUT:
        return "fit"
    if GATE_START <= t <= u < GATE_CUT:
        return "gate"
    if FORWARD_START <= t <= u < CUT:
        return "forward"
    return "purged"


def target_path(mid, anchor, width):
    used = 0
    for i, p in enumerate(mid, 1):
        if not np.isfinite(p):
            return "unresolved_gap_first", np.nan, i, used
        used += 1
        change = 1e4 * np.log(p / anchor)
        if abs(change) >= width:
            return "upper_witness" if change > 0 else "lower_witness", 1., i, used
    return "no_hit", 0., 0, used


def at_risk(day, market, origin, clock, mid, price_features, width):
    status, t0, lo, hi = clock
    record = {
        "market": market, "date_id": int(day.date_id), "date": day.session, "year": int(day.year),
        "origin": origin, "origin_status": status, "ny_start": int(day.ny_start),
        "origin_minute": int(day.ny_start + t0) if t0 >= 0 else -1,
        "candidates": 0, "active_scheduled": 0, "retired_by_prior_hit": 0, "retired_by_prior_missing": 0,
    }
    if t0 < 0:
        return record, [], []
    anchor = mid[t0 - 1]
    log_move = 1e4 * np.log(mid / anchor)
    prefix_low = np.minimum.accumulate(log_move[t0 - 1:])
    prefix_high = np.maximum.accumulate(log_move[t0 - 1:])
    # The earliest usable-or-missing observation is consulted only if its start is before a proposed T.
    ended = np.flatnonzero(~np.isfinite(log_move[t0:]) | (np.abs(log_move[t0:]) >= width))
    first_end = t0 + ended[0] if len(ended) else NY_MINUTES
    potential = np.arange(t0, min(t0 + TICK * MAX_AGE, NY_MINUTES - TICK) + 1, TICK)
    record["candidates"] = len(potential)
    inactive = first_end < potential
    if inactive.any():
        key = "retired_by_prior_missing" if not np.isfinite(log_move[first_end]) else "retired_by_prior_hit"
        record[key] = int(inactive.sum())
    active = potential[~inactive]
    record["active_scheduled"] = len(active)
    x, y = [], []
    for t in active:
        start = int(day.ny_start + t)
        maturity = start + TICK
        stage = part(start, maturity)
        age = (t - t0) // TICK
        physical = {"market": market, "date_id": int(day.date_id), "origin": origin, "age": int(age),
                    "day": day.session, "year": int(day.year), "t": start, "u": maturity, "part": stage}
        drift = log_move[t - 1] / width
        p = {
            **physical, "origin_minute": int(day.ny_start + t0), "first_break_lower": lo, "first_break_upper": hi,
            "path_anchor": anchor, "barrier_bps": width, "ny_elapsed": int(t), "weekday": int(day.weekday),
            **{name: v[t - 1] for name, v in price_features.items()},
            "last_midpoint": mid[t - 1], "max_known_quote_minute": start - 1,
            "move_from_anchor": drift, "remaining_near": 1 - abs(drift), "remaining_far": 1 + abs(drift),
            "max_seen_from_anchor": prefix_high[t - t0] / width,
            "min_seen_from_anchor": prefix_low[t - t0] / width,
            "breakout_distance": float(max(0., 1e4 * np.log(anchor / hi), 1e4 * np.log(lo / anchor))) if np.isfinite(lo) else np.nan,
            "opening_range_bps": float(1e4 * np.log(hi / lo)) if np.isfinite(lo) else np.nan,
        }
        assert np.isfinite(p["last_midpoint"]) and abs(drift) < 1
        x.append(p)
        if stage in ("fit", "gate"):
            label_state, value, witness, observations = target_path(mid[t:t + TICK], anchor, width)
            y.append({**physical, "outcome_state": label_state, "hit": value,
                      "first_witness_offset": witness, "preceding_exact_minutes": observations})
    return record, x, y


def market_panel(market):
    seal_name = f"SOURCE_{market}.json"
    if (ROOT / seal_name).exists():
        verify(seal_name)
        return
    verify("REGISTRATION.json")
    tape = c.source.Tape(market)
    roster = clocks(market)
    width, scale = calibrate(tape, roster)
    episodes, features, outcomes = [], [], []
    for day in roster.itertuples(index=False):
        if day.clock_supported:
            st = int(day.ny_start)
            quote = exact_quotes(tape, np.arange(st, st + NY_MINUTES))
            midpoint = quote.mean(axis=1)
            origins = origin_times(midpoint)
            base_cols = market_features(quote)
        else:
            midpoint = base_cols = None
            origins = (("calendar_unavailable", -1, np.nan, np.nan),) * 2
        for name, clock in zip(ORIGINS, origins, strict=True):
            record, rows, labels = at_risk(day, market, name, clock, midpoint, base_cols, width)
            episodes.append(record)
            features.extend(rows)
            outcomes.extend(labels)
    f = pd.DataFrame(features)
    y = pd.DataFrame(outcomes)
    assert not f.duplicated(KEY).any() and not y.duplicated(KEY).any()
    assert f.age.between(0, MAX_AGE).all() and (f.t - f.origin_minute).eq(TICK * f.age).all()
    assert (f.max_known_quote_minute == f.t - 1).all()
    assert not f.loc[f.part.eq("forward"), KEY].merge(y[KEY], on=KEY).shape[0]
    momentum, matched = archive.lookup(market, 5, f.t.to_numpy(np.int64), side=1, fields=MOMENTUM)
    for k in MOMENTUM:
        f[k] = momentum[k].to_numpy()
    f["momentum_exact_clock"] = matched
    table(f"RISK_{market}.parquet", f)
    table(f"EARLIER_{market}.parquet", y)
    table(f"EPISODES_{market}.csv", pd.DataFrame(episodes))
    table(f"SCALE_{market}.csv", scale)
    _, _, _, arch, _ = archive.tape(market, 5)
    seal(seal_name, (f"RISK_{market}.parquet", f"EARLIER_{market}.parquet", f"EPISODES_{market}.csv",
                     f"SCALE_{market}.csv", "REGISTRATION.json"), threshold_market_bps=width,
         safe_tape=tape.receipt, project_tape_sha256=arch, forward_labels_constructed=0)
    print(market, len(f), len(y), width, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        registration()
    else:
        market_panel(sys.argv[1])
