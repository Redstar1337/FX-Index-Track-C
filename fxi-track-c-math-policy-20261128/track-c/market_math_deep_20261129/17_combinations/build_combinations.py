"""Same-clock setup-free prefixes and exact paid outcome projections."""

import os
from pathlib import Path
import sys

for env_key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_key] = "1"

ROOT = Path(__file__).resolve().parent
WAVE = ROOT.parent.parent / "market_math_wave1_20261129"
PRIOR = ROOT.parent / "13_primes"
sys.path[:0] = [str(ROOT.parent), str(WAVE), str(PRIOR)]
import common as c
import project_features as archive
from build_primes import clocks, exact_quotes, market_features, rolling
import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.special import ndtr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
PROTOCOL = "e9cca7b76b59a8114dc098682ba213f364d57c8c5c0ca611057e7adcbe9ecdc8"
WAVE_PIN = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
SUPPLEMENT = "1f383234c3645c7e602314e01d09484f4fed2e8c0715b80dfbedac93512941cf"
ARCHIVE_PIN = "9e3f9b3fd0801c53e1263782b220602e5cae6569e0c9805b8ba7e0ad084f6a6a"
MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
FRAMES = (5, 15)
WINDOW = 390
HORIZON = 30
PAY_PRICE = ("long", "short", "stress_long", "stress_short")
NATIVE_PRICE = (
    "return_1_bps", "return_3_bps", "return_5_bps", "tr20_bps", "tr5_tr20", "close_from_open_tr20", "range12_tr20",
)
PROJECT = (*NATIVE_PRICE, *archive.MOMENTUM)
LOCAL = (
    "return1", "return5", "return15", "return30", "volatility5", "volatility30", "past_range30", "spread_bps",
)
COMMON = ("is_index", "quote_body", "rounded_cost_bps")
MAIN = ("trend", "remaining_range", "approach", "volatility_scale")
COMPONENTS = {
    "price_vol": (*COMMON, *LOCAL, *NATIVE_PRICE, "prior_range_bps", "current_range_bps"),
    "momentum_path": (*COMMON, *archive.MOMENTUM, "path_efficiency30", "path_from_open", "return5", "return15", "volatility30"),
    "geometry_time": (
        *COMMON, *MAIN, "remaining_bps", "distance_up", "distance_down", "prior_position", "elapsed_sin", "elapsed_cos",
        "past_range30", "diffusion_tail", "weekday",
    ),
}
KEY = ["market", "t"]


def minutes(value):
    return int(pd.Timestamp(value, tz="UTC").timestamp() // 60)


FIT_CUT = minutes("2016-12-17")
REHEARSAL_START = minutes("2017-01-01")
CALIBRATION_CUT = minutes("2017-07-01")
SELECTION_START = minutes("2017-07-08")
REHEARSAL_CUT = minutes("2017-12-17")
FORWARD_START = minutes("2018-01-01")
RESERVE = minutes("2022-01-01")
STOP = minutes("2021-12-21")
MIN = 60_000


def stage(t, mature):
    if mature < FIT_CUT:
        return "fit"
    if t >= REHEARSAL_START and mature < CALIBRATION_CUT:
        return "calibrate"
    if t >= SELECTION_START and mature < REHEARSAL_CUT:
        return "select"
    if t >= FORWARD_START and mature < STOP:
        return "forward"
    return "purged"


def save(name, record):
    c.save(ROOT / name, record)


def table(name, frame):
    if name.endswith(".csv"):
        c.save_csv(ROOT / name, frame)
    else:
        c.save_frame(ROOT / name, frame)


def verify(name):
    w = c.load(ROOT / name)
    for file, digest in w["files"].items():
        assert c.digest(ROOT / file) == digest, file
    return w


def seal(name, files, **more):
    row = {"files": {file: c.digest(ROOT / file) for file in files}, **more}
    if (ROOT / name).exists():
        existing = verify(name)
        existing.pop("utc")
        assert existing == row
    else:
        save(name, {**row, "utc": c.utc()})


def register():
    assert c.digest(ROOT / "PROTOCOL.md") == PROTOCOL
    assert c.digest(WAVE / "DELIVERY.json") == WAVE_PIN
    assert c.digest(ROOT.parent / "FINAL_BATCH_INPUTS.md") == SUPPLEMENT
    assert c.digest(ROOT.parent / "project_features.py") == ARCHIVE_PIN
    prior = c.load(PRIOR / "DELIVERY.json")["files"]
    assert c.digest(PRIOR / "build_primes.py") == prior["build_primes.py"]
    seal("REGISTRATION.json", ("PROTOCOL.md", "build_combinations.py"),
         wave_input=WAVE_PIN, final_batch_input=SUPPLEMENT, prior_safe_clock_features=prior["build_primes.py"],
         archived_feature_reader=ARCHIVE_PIN, reserved_from="2022-01-01", new_forward_outcomes=0)


def safe_div(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
                     where=np.isfinite(b) & (b > 0))


def daily_state(q, previous_ranges):
    x = q.mean(axis=1)
    outer = x[4::5]
    qvalid = np.isfinite(outer)
    now_range = 1e4 * np.log(np.nanmax(outer) / np.nanmin(outer)) if qvalid.sum() >= 75 else np.nan
    valid = np.isfinite(previous_ranges)
    prior = float(np.median(np.asarray(previous_ranges)[valid])) if valid.sum() >= 6 else np.nan
    hi = np.maximum.accumulate(outer)
    lo = np.minimum.accumulate(outer)
    visited = 1e4 * np.log(hi / lo)
    return x, visited, prior, now_range


def complete_bars(q, frame):
    blocks = q.reshape(WINDOW // frame, frame, 2)
    return np.isfinite(blocks).all(axis=(1, 2))


def clock_rows(market, d, q, prior_ranges, previous_boundary):
    x, visited, prior, now_range = daily_state(q, prior_ranges)
    local = market_features(q)
    mid_log = 1e4 * np.log(x)
    diff = np.r_[np.nan, np.abs(np.diff(mid_log))]
    total30 = rolling(diff, 30, "sum")
    lower = rolling(mid_log, 30, "min")
    upper = rolling(mid_log, 30, "max")
    rows = []
    index = market not in c.source.FX
    point_value = 2 if market == "USTech" else 5
    for frame in FRAMES:
        ready = complete_bars(q, frame)
        stops = np.arange(frame, WINDOW - HORIZON - 1, frame)
        for offset in stops:
            t = int(d.ny_start + offset)
            maturity = t + HORIZON + 2
            st = stage(t, maturity)
            k = offset - 1
            bar = offset // frame - 1
            price = x[k]
            ru = upper[k] - mid_log[k]
            rd = mid_log[k] - lower[k]
            spread = local["spread_bps"][k]
            physics = float(2 * ndtr(-10. / local["volatility30"][k])) if local["volatility30"][k] > 0 else np.nan
            spot = (1e4 * (0.75 + 1.22 / point_value) / price) if index else 1 + spread
            geometry = safe_div(price - previous_boundary[1], previous_boundary[0] - previous_boundary[1]).item()
            visit = visited[offset // 5 - 1]
            current = {
                "market": market, "frame": frame, "date": d.session, "date_id": int(d.date_id), "year": int(d.year),
                "t": t, "fill": t + 1, "exit": t + 31, "mature": maturity, "stage": st,
                "feature_supported": bool(ready[bar]), "is_index": int(index), "week_observation": int(d.weekday),
                "weekday": int(d.weekday), "quote_body": 1e4 * np.log(price / x[offset - frame]),
                "mid_decision": price, "rounded_cost_bps": spot,
                "prior_range_bps": prior, "usable_history_windows": int(np.isfinite(prior_ranges).sum()),
                "current_range_bps": visit,
                "path_from_open": mid_log[k] - mid_log[4],
                "path_efficiency30": safe_div(abs(local["return30"][k]), total30[k]).item(),
                "trend": safe_div(local["return15"][k], local["volatility30"][k]).item(),
                "remaining_range": np.clip((prior - visit) / prior, 0, 1) if prior > 0 else np.nan,
                "remaining_bps": np.clip(prior - visit, 0, np.inf), "approach": safe_div(rd - ru, rd + ru).item(),
                "volatility_scale": np.log1p(local["volatility30"][k]),
                "distance_up": ru, "distance_down": rd, "prior_position": geometry,
                "elapsed_sin": np.sin(2 * np.pi * offset / WINDOW), "elapsed_cos": np.cos(2 * np.pi * offset / WINDOW),
                "diffusion_tail": physics, "last_source_start_minute": t - 1,
                **{v: local[v][k] for v in LOCAL},
            }
            rows.append(current)
    outer = x[4::5]
    boundary = (float(np.nanmax(outer)), float(np.nanmin(outer))) if np.isfinite(now_range) else (np.nan, np.nan)
    return rows, now_range, boundary


def cash_returns(market, entry_bid, entry_ask, mark_bid, mark_ask, stress):
    if market in c.source.FX:
        add = .00001 if stress else 0
        ex_long, out_long = entry_ask + add, mark_bid - add
        ex_short, out_short = entry_bid - add, mark_ask + add
        buy = (out_long - ex_long - .00005 * (out_long + ex_long)) * 1e4 / ex_long
        sell = (ex_short - out_short - .00005 * (ex_short + out_short)) * 1e4 / ex_short
    else:
        pad = .5 if stress else .375
        point = 2 if market == "USTech" else 5
        fee = 1.22 / point
        entry = (entry_bid + entry_ask) / 2
        exit_price = (mark_bid + mark_ask) / 2
        buy = (exit_price - entry - 2 * pad - fee) * 1e4 / (entry + pad)
        sell = (entry - exit_price - 2 * pad - fee) * 1e4 / (entry - pad)
    return buy, sell


def payoffs(tape, rows, allow_forward):
    f = rows[[*KEY, "fill", "exit", "mature", "stage", "date_id", "year"]].drop_duplicates(KEY).reset_index(drop=True)
    assert (f.exit - f.fill).eq(HORIZON).all() and (f.mature < STOP).all()
    if allow_forward:
        assert f.stage.eq("forward").all() and f.t.ge(FORWARD_START).all()
    else:
        assert f.mature.lt(REHEARSAL_CUT).all() and not f.stage.eq("forward").any()
    b0, a0, p0, entry_event = tape.opens(f.fill.to_numpy(np.int64) * MIN)
    b1, a1, p1, exit_event = tape.opens(f.exit.to_numpy(np.int64) * MIN)
    valid = p0 & p1
    signed = 1e4 * np.log((b1 + a1) / (b0 + a0))
    label = np.select([signed <= -10, signed >= 10], (0, 2), default=1.)
    buy, sell = cash_returns(tape.market, b0, a0, b1, a1, False)
    stress_buy, stress_sell = cash_returns(tape.market, b0, a0, b1, a1, True)
    return f.assign(
        label=np.where(valid, label, np.nan), gross_bps=signed, long=buy, short=sell,
        stress_long=stress_buy, stress_short=stress_sell, entry_observed=p0, exit_observed=p1,
        entry_bid=b0, entry_ask=a0, mark_bid=b1, mark_ask=a1, entry_event_ms=entry_event, mark_event_ms=exit_event,
    )


def prepare_market(market):
    verify("REGISTRATION.json")
    tape = c.source.Tape(market)
    grid = clocks(market)
    st = []
    prior_ranges = []
    previous_boundary = (np.nan, np.nan)
    for r in grid.itertuples(index=False):
        if not r.clock_supported:
            continue
        dawn = int(r.ny_start)
        quote = exact_quotes(tape, np.arange(dawn, dawn + WINDOW))
        rows, rang, boundary = clock_rows(market, r, quote, prior_ranges[-20:], previous_boundary)
        st.extend(rows)
        prior_ranges.append(rang)
        previous_boundary = boundary
    f = pd.DataFrame(st)
    f["archived_clock_seen"] = False
    seals = {}
    for frame in FRAMES:
        take = f.frame.eq(frame)
        fr, seen = archive.lookup(market, frame, f.loc[take, "t"].to_numpy(np.int64), side=1, fields=PROJECT)
        for name in PROJECT:
            f.loc[take, name] = fr[name].to_numpy()
        f.loc[take, "archived_clock_seen"] = seen
        _, _, _, seals[str(frame)], _ = archive.tape(market, frame)
    assert not f.duplicated([*KEY, "frame"]).any() and (f.last_source_start_minute < f.t).all()
    earlier = payoffs(tape, f.loc[f.stage.isin(("fit", "calibrate", "select"))], allow_forward=False)
    table(f"PREFIX_{market}.parquet", f)
    table(f"EARLIER_{market}.parquet", earlier)
    table(f"CALENDAR_{market}.csv", grid[["session", "date_id", "year", "ny_start", "ny_end", "clock_supported", "calendar_status"]])
    seal(f"SOURCE_{market}.json", ("REGISTRATION.json", f"PREFIX_{market}.parquet", f"EARLIER_{market}.parquet",
                                  f"CALENDAR_{market}.csv"),
         safe_tape=tape.receipt, indicator_source_seals=seals, forward_values_joined=0,
         ordinary_feature_families=COMPONENTS, interaction_main_effects=MAIN)
    print(market, "prepared", len(f), len(earlier), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        register()
    else:
        prepare_market(sys.argv[1])
