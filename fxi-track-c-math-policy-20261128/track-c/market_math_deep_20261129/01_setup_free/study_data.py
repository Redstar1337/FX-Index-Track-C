"""Hash-bound pre-2022 inputs and causal prefixes for the setup-free study."""
from pathlib import Path
from functools import lru_cache
import os
import sys

sys.dont_write_bytecode = True
for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

ROOT = Path(__file__).resolve().parent
DEEP = ROOT.parent
WAVE = DEEP.parent / "market_math_wave1_20261129"
sys.path.insert(0, str(WAVE))
sys.path.insert(0, str(DEEP))

import common as wave
import project_features as project
import numpy as np
import pandas as pd
from numba import njit

WAVE_PIN = "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098"
PARENT_PIN = "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a"
TAPE_PIN = "84b41a18f46e287835114b9ebeead56ded0c321f136cf8c8bd224625f6bbac3b"
KEY = ["date_id", "t", "side"]
LOCAL = [
    "elapsed_ret5", "elapsed_ret15", "elapsed_ret30", "elapsed_ret60",
    "rv15", "rv30", "rv60", "relative_eff15", "relative_eff30", "relative_eff60",
    "body_fraction", "wick_imbalance", "move_from_book_open", "book_observed_spread",
]
PRICE_ARCHIVE = [
    "return_1_bps", "return_3_bps", "return_5_bps", "return_12_bps", "return_24_bps",
    "tr20_bps", "tr5_tr20", "range3_tr20", "range12_tr20", "range24_tr20",
    "range12_adverse_edge", "range12_favorable_edge", "contiguous_signal_bars",
    "prior_clock_gap_minutes", "opening_gap", "prior_session_position_unclipped",
    "session_london_only", "session_new_york_only", "session_overlap",
]
STRUCTURE_ARCHIVE = [
    "close_from_open_tr20", "range3_adverse_edge", "range3_favorable_edge",
    "range24_adverse_edge", "range24_favorable_edge",
]
MOMENTUM = list(project.MOMENTUM) + ["macd_slope", "macd_curvature", "rads_slope"]
PRICE = [
    "side", "session_fraction", "time_left", "utc_sin", "utc_cos", "sep_bps", "span_bps",
    "sf_location", "since_open_complete", "prior_level_bps", "cost_bps",
    "has_exact_archived_clock", *LOCAL[:7], *LOCAL[-2:], *PRICE_ARCHIVE,
]
STRUCTURE = [
    "used14", "used10", "used20", "round_dist", "age5", *LOCAL[7:12], *STRUCTURE_ARCHIVE,
]
FEATURES = {"price": PRICE, "structure": PRICE + STRUCTURE, "augmented": PRICE + STRUCTURE + MOMENTUM}
LABELS = ["entry_status", "exit_i", "entry", "exit", "net", "stress", "reason", "eqmask"]
ABI = ["market_io.py", "paths.py", "common.py", "rulers.py", "verify_wave.py", "FORECAST_LOCK.json",
       "PROTOCOL.md", "REVIEWED_20.csv", "SOURCE_LIMITS.json"]
CHECK = {
    "2018-03-12": "EURUSD",
    "2018-01-03": "USTech",
}


@lru_cache(maxsize=1)
def wave_manifest():
    path = WAVE / "DELIVERY.json"
    assert wave.digest(path) == WAVE_PIN
    return wave.load(path)["files"]


def wave_file(name):
    path = WAVE / name
    assert wave.digest(path) == wave_manifest()[name], path
    return path


def stage(name, files, **extra):
    out = {"files": {file: wave.digest(ROOT / file) for file in files}, **extra}
    path = ROOT / name
    if path.exists():
        old = wave.load(path)
        old.pop("utc")
        assert old == out, name
    else:
        wave.save(path, {**out, "utc": wave.utc()})


def verified(name):
    out = wave.load(ROOT / name)
    for file, expected in out["files"].items():
        assert wave.digest(ROOT / file) == expected, (name, file)
    return out


def save(name, value):
    wave.save(ROOT / name, value)


def write(name, frame):
    wave.save_csv(ROOT / name, frame) if name.endswith(".csv") else wave.save_frame(ROOT / name, frame)


@lru_cache(maxsize=1)
def source_bindings():
    prior = wave.OLD / "DELIVERY.json"
    tape = wave.LANE / "multi_market_ew" / "DELIVERY.json"
    assert wave.digest(prior) == PARENT_PIN and wave.digest(tape) == TAPE_PIN
    old = wave.load(prior)["files"]
    tapes = wave.load(tape)["files_sha256"]
    upstream = {
        "../BRIEF.md": DEEP / "BRIEF.md",
        "../SOURCE_MAP.md": DEEP / "SOURCE_MAP.md",
        "../project_features.py": DEEP / "project_features.py",
        "wave/DELIVERY.json": WAVE / "DELIVERY.json",
        "old/DELIVERY.json": prior,
        "tape/DELIVERY.json": tape,
        "agenda/EXPERIMENTS_01_20.csv": wave.LANE / "market_math_research_agenda_shopster_20261129" / "EXPERIMENTS_01_20.csv",
        "indicator/INDICATOR_SOURCES.md": wave.EV / "fxi-track-c-feature-handoff-20261129" / "INDICATOR_SOURCES.md",
        "feature_archive/DELIVERY.json": project.ARCHIVE / "DELIVERY.json",
    }
    upstream.update({f"wave/{file}": wave_file(file) for file in ABI})
    for name in ["leg_sources.py", "SOURCES.json", "SESSIONS_EURUSD.parquet", "SESSIONS_USTech.parquet"]:
        p = wave.OLD / name
        assert wave.digest(p) == old[name]
        upstream["old/" + name] = p
    for name in ["panel_market.py", "bind_inputs.py", "SOURCES.json"]:
        p = tape.parent / name
        assert wave.digest(p) == tapes[name]
        upstream["tape/" + name] = p
    assert wave.digest(upstream["feature_archive/DELIVERY.json"]) == project.ARCHIVE_PIN
    frozen_features = {}
    for market in wave.MARKETS:
        for period in ("FEATURES", "PRIOR", "FORWARD"):
            name = f"{period}_{market}.json"
            file = wave_file(name)
            upstream["wave/" + name] = file
            for n, h in wave.load(file)["files"].items():
                assert wave_manifest()[n] == h
                frozen_features[n] = h
    return {
        "sources": {name: {"path": str(path), "sha256": wave.digest(path)} for name, path in upstream.items()},
        "expected_wave_parquet_sha256": frozen_features,
        "reserve_begin": "2022-01-01",
        "last_eligible_session": "2021-12-20",
    }


def days(market):
    table = wave.days(market)
    table = table[table.admitted].reset_index(drop=True)
    assert table.date_id.is_monotonic_increasing and table.date_id.is_unique
    assert table.session.min() >= "2013-01-01" and table.session.max() <= "2021-12-20"
    return table


def source_reader(market):
    tape = wave.source.Tape(market)
    receipt = tape.receipt
    expected = wave.load(wave_file(f"FEATURES_{market}.json"))
    assert receipt["archive_sha256"] == expected["tape"]
    assert receipt["latest_decoded_normalized_minute"] == expected["max_decoded"]
    assert receipt["latest_decoded_normalized_minute"] < "2022-01-01"
    return tape


@njit
def local_day(quotes, native, frame, last_to_read):
    """Each row only touches the completed prefix ending immediately before t."""
    count = (len(quotes) - 3) // frame
    x = np.full((count, 14), np.nan)
    mid = (quotes[:, 3] + quotes[:, 7]) / 2.
    latest = min(last_to_read, count)
    for k in range(latest):
        t = (k + 1) * frame
        if not np.isfinite(native[k, 0]):
            continue
        price = quotes[t - 1, 3]
        op, high, low = native[k, 0], native[k, 1], native[k, 2]
        if high > low:
            x[k, 10] = (price - op) / (high - low)
            x[k, 11] = ((min(op, price) - low) - (high - max(op, price))) / (high - low)
        if np.isfinite(quotes[0, 0]):
            x[k, 12] = 1e4 * np.log(price / quotes[0, 0])
        x[k, 13] = 1e4 * (quotes[t - 1, 7] - price) / price
        for col, lookback in enumerate((5, 15, 30, 60)):
            if t <= lookback or not np.isfinite(mid[t-lookback-1:t]).all():
                continue
            window = mid[t-lookback-1:t]
            steps = np.diff(np.log(window)) * 1e4
            move = 1e4 * np.log(window[-1] / window[0])
            x[k, col] = move
            if col:
                x[k, 3+col] = np.sqrt((steps * steps).sum())
                length = np.abs(steps).sum()
                x[k, 6+col] = move / length if length else 0.
    return x


def feature_names():
    names = {name: columns for name, columns in FEATURES.items()}
    for arm, fields in names.items():
        assert len(fields) == len(set(fields)), arm
    return names


def prepare(market):
    roster = days(market)
    source = source_reader(market)
    bits = {fr: [] for fr in wave.FRAMES}
    traces = {fr: None for fr in wave.FRAMES}
    for day in roster.itertuples(index=False):
        quotes, liquidation = wave.source.market_day(source, day.open_minute, day.close_minute)
        for frame in wave.FRAMES:
            bars = wave.source.native(quotes, frame)
            count = (len(quotes) - 3) // frame
            t = np.arange(1, count + 1, dtype=np.int16) * frame
            x = local_day(quotes, bars, frame, count)
            mids = ((quotes[t-1, 3]+quotes[t-1, 7]) / 2.).copy()
            mids[~np.isfinite(bars[:count, 0])] = np.nan
            chunks = np.repeat(x, 2, axis=0)
            side = np.tile(np.array([1, -1], dtype=np.int8), count)
            chunks[:, [0, 1, 2, 3, 7, 8, 9, 10, 11, 12]] *= side[:, None]
            tab = pd.DataFrame(chunks.astype(np.float32), columns=LOCAL)
            tab["date_id"] = np.int32(day.date_id)
            tab["side"] = side
            tab["t"] = np.repeat(t, 2)
            tab["year"] = np.int16(day.year)
            tab["open_minute"] = np.int32(day.open_minute)
            tab["flat"] = np.int16(day.flatten_minute - day.open_minute)
            tab["utc"] = day.open_minute + tab.t.astype("int32")
            tab["decision_mid"] = np.repeat(mids, 2)
            bits[frame].append(tab)
            supported = np.flatnonzero(np.isfinite(x[:, 3]))
            if (traces[frame] is None and day.year == 2018 or CHECK.get(day.session) == market) and len(supported):
                k = supported[0]
                time = int(t[k])
                # Keep the original scheduled axis and replace all inaccessible future quotes.
                altered = quotes.copy()
                altered[time:] = np.nan
                masked = local_day(altered, wave.source.native(altered, frame), frame, k+1)
                np.testing.assert_allclose(x[k], masked[k], rtol=0, atol=0, equal_nan=True)
                close = quotes[time-1, 3]
                traces[frame] = {
                    "session": day.session, "decision_minute_utc": int(day.open_minute + time),
                    "t": time, "decision_bid": float(close), "decision_ask": float(quotes[time-1, 7]),
                    "prefix_rebuild_equal": True, "prefix_boundary": "strictly before the decision minute",
                    "ret60_bps": float(x[k, 3]), "rv60_bps": float(x[k, 6]),
                    "liquidation_close_long": float(liquidation[0, time-1, 1]),
                }
    paths, participation = [], []
    for frame in wave.FRAMES:
        data = pd.concat(bits.pop(frame), ignore_index=True)
        w = pd.read_parquet(wave_file(f"FEATURES_{market}_{frame}.parquet"))
        keep = [*KEY, "year", "decision_mid", "origin_offset", "sep_bps", "span_bps",
                "sf_location", "since_open_complete", "used14", "used10", "used20",
                "prior_level_dist", "round_dist", "age5"]
        pd.testing.assert_frame_equal(data[[*KEY, "year"]], w[[*KEY, "year"]], check_dtype=False)
        np.testing.assert_allclose(data.decision_mid, w.decision_mid, rtol=0, atol=0, equal_nan=True)
        data = pd.concat([data, w[keep[5:]].astype("float32")], axis=1)
        data["session_fraction"] = data.t / (data.flat + 1.)
        data["time_left"] = (data.flat-data.t).astype("float32")
        angle = 2 * np.pi * (data.utc % 1440) / 1440.
        data["utc_sin"], data["utc_cos"] = np.sin(angle), np.cos(angle)
        data["prior_level_bps"] = data.prior_level_dist * 5. * np.expm1(data.sep_bps / 1e4) * 1e4
        _, _, rate, fee = wave.source.numbers(market)
        data["cost_bps"] = -data.origin_offset + 2e4 * (rate + fee / data.decision_mid)
        data["price_ready"] = np.isfinite(data.sep_bps) & (data.sep_bps > 0) & data.decision_mid.notna()
        lookup = data.utc.between(project.LOW, project.HIGH-1)
        archive = PRICE_ARCHIVE + STRUCTURE_ARCHIVE + MOMENTUM
        values, exact = project.lookup(market, frame, data.utc[lookup].to_numpy(), data.side[lookup].to_numpy(), archive)
        data[archive] = pd.DataFrame(np.nan, index=data.index, columns=archive, dtype="float32")
        data.loc[lookup, archive] = values.to_numpy()
        data["has_exact_archived_clock"] = False
        data.loc[lookup, "has_exact_archived_clock"] = exact
        data[FEATURES["augmented"]] = data[FEATURES["augmented"]].astype("float32")
        data["side"] = data.side.astype("int8")
        assert not np.isinf(data[FEATURES["augmented"]].to_numpy()).any()
        for year, group in data.groupby("year"):
            participation.append(
                {"market": market, "frame": frame, "year": int(year), "side_rows": len(group),
                 **{name: int(group[name].notna().sum()) for name in FEATURES["augmented"] if name != "side"},
                 "archived_matches": int(group.has_exact_archived_clock.sum()),
                 "geometry_and_clock_ready": int(group.price_ready.sum())}
            )
        file = f"PREFIX_{market}_{frame}.parquet"
        write(file, data)
        paths.append(file)
        tracer = traces[frame]
        assert tracer is not None
        hit = data[(data.utc == tracer["decision_minute_utc"]) & (data.side == 1)].iloc[0]
        tracer["exact_archived_clock"] = bool(hit.has_exact_archived_clock)
        tracer["archived_indicators"] = {
            field: float(hit[field]) if np.isfinite(hit[field]) else None for field in MOMENTUM
        }
        print("prepared", market, frame, len(data), flush=True)
    partition = f"FEATURE_SUPPORT_{market}.csv"
    write(partition, pd.DataFrame(participation))
    stage(f"PREFIX_{market}.json", [*paths, partition], tape=source.receipt,
          source_prefix_traces=traces, project_archive=project.ARCHIVE_PIN,
          archive_partitions={frame: project.tape(market, frame)[3] for frame in wave.FRAMES})


def label_table(market, frame, period, prefixes):
    label = pd.read_parquet(wave_file(f"{period}_{market}_{frame}.parquet"), columns=KEY + LABELS + ["year"])
    pd.testing.assert_frame_equal(prefixes[[*KEY, "year"]].reset_index(drop=True),
                                 label[[*KEY, "year"]], check_dtype=False)
    return label[LABELS].reset_index(drop=True)
