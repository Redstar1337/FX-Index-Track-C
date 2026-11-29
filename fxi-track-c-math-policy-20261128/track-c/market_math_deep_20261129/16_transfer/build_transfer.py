"""Build the safe native feature panel and strictly earlier outcome labels for experiment 16."""

import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parent
LANE = ROOT.parent.parent
WAVE = LANE / "market_math_wave1_20261129"
sys.path.insert(0, str(WAVE))

import common as c
from datetime import datetime, timezone
from hashlib import file_digest
import json
from numba import njit
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rulers import build as qualified_rulers
from fx_index.fast_trend_sweep import _rads
from fx_index.shopster_stochastic_completion import _ema174

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
WIDTHS = (1, 3, 5, 10, 15, 30, 60, 120, 240)
DAILY = 1440
FRAMES = (*WIDTHS, DAILY)
HIGHER = {1: 5, 3: 15, 5: 15, 10: 30, 15: 60, 30: 60, 60: 120, 120: 240, 240: DAILY, DAILY: 60}
CLOSED = {"documented_closed", "exchange_cash_closed"}
HEADS = ("up", "abs10")
MIN = 60_000
SEED = 291129
PROTOCOL = "72fb92bf84bd85aea46f89247898866109e8054c06f34a37a82adb02ec0aa1f7"
SOURCE_PINS = {
    "../BRIEF.md": "f95d82364080879ce0accb9ca25886daae6f605e47c4e75ea99be436e3c3eafd",
    "../../market_math_wave1_20261129/DELIVERY.json": "586697af947a1cd925d80f30202070e2f5464f9abe4389865101331171b6f098",
    "../../market_math_wave1_20261129/rulers.py": "9847fb847583df0a96bb7473593e03e494b370ef3c7930be35b486ceca5fdd93",
    "../../multi_market_ew/panel_market.py": "745b5fb1cb01bcf8e8c473a31a8fb339b3510fdf764f41e2936ecf984dc5adcb",
    "../../multi_market_ew/bind_inputs.py": "3ae6078cbd17927a313472838e1003d6e64361adc2ea12ac1c47b35e4c5ff752",
    "../../multi_market_ew/SOURCES.json": "204bf7247ccd48efe5fd638b3466efe5aae19dfe963943cf2edc1c09ee7b4fff",
    "../../adr_leg_experiment_20261129_r2/DELIVERY.json": "8379540887602ae781b5cf6f91b8cde38d3843dc6ab1551f441d28035cb0f40a",
}
RECONCILIATION = c.EV / "fxi-entry-clock-and-proxy-validation-20261127/track-b/supplement/feature-support/FEATURE_AXIS_RECONCILIATION.md"
FIELDS = c.EV / "fxi-track-b-cross-timeframe-20261126/run/04_development_tapes/EURUSD-1m/FIELDS.json"
FIELDS_SHA = "1675a0c14b132c4e5104fc6746b250780a7f8b27fe0289f55d62ce378fa94742"

META = ("t", "u", "date_id", "complete", "session_elapsed")
RETURNS = tuple(f"return_{n}_bps" for n in (1, 3, 5, 12, 24))
PRICE = (
    *RETURNS, "tr20_bps", "tr5_tr20", "source_spread_bps", "body_bps", "bar_range_bps",
    "close_from_open_tr20", "range3_tr20", "range12_tr20", "range24_tr20",
    "clock_sin", "clock_cos", "span_expected",
)
MOMENTUM = ("macd", "macd_change", "rads_level", "rads_gap", "ema174_distance")
NATIVE = (
    *PRICE, "contiguous_signal_bars", "prior_clock_gap_minutes", "minutes_since_open",
    "minutes_until_close", "range_sofar_bps", "move_from_session_open", "opening_gap",
    "prior_session_position_unclipped", "closevol5_bps", *MOMENTUM,
)
ELAPSED_RAW = ("elapsed_r30_bps", "elapsed_r60_bps", "elapsed_r120_bps", "elapsed_rv30_bps")
ELAPSED = (*ELAPSED_RAW, "source_spread_bps", "clock_sin", "clock_cos", "minutes_since_open", "minutes_until_close")
CONTEXT_RAW = ("return_1_bps", "body_bps", "bar_range_bps", "tr20_bps", "macd")
CONTEXT = ("higher_age_minutes", *(f"higher_{key}" for key in CONTEXT_RAW))
BASE_DTYPE = np.dtype([(key, "<f8") for key in (
    "t", "u", "date_id", "session_elapsed", "session_end", "bid_o", "bid_h", "bid_l", "bid_c",
    "ask_c", "session_o", "prefix_h", "prefix_l", "prev_c", "prev_h", "prev_l", *ELAPSED_RAW,
)])


def minute(value):
    return int(pd.Timestamp(value, tz="UTC").timestamp() // 60)


FLOOR = minute("2013-01-01")
START_2017 = minute("2017-01-01")
CUT_2016 = minute("2016-12-17")
CUT_2017 = minute("2017-12-17")
START_2018 = minute("2018-01-01")
STOP = minute("2021-12-21")
RESERVE = minute("2022-01-01")


def hash_file(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(name, obj):
    c.put(ROOT / name, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_table(name, frame):
    path = ROOT / name
    stage = path.with_suffix(path.suffix + ".partial")
    if path.exists() or stage.exists():
        raise ValueError(f"Output already exists: {path}")
    if path.suffix == ".csv":
        frame.to_csv(stage, index=False, lineterminator="\n", float_format="%.12g")
    else:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False, nthreads=1), stage,
                       compression="zstd", row_group_size=65_536, use_dictionary=False)
    stage.rename(path)


def seal(name, files, **extra):
    obj = {"files": {file: hash_file(ROOT / file) for file in files}, **extra}
    if (ROOT / name).exists():
        existing = read_json(ROOT / name)
        existing.pop("utc")
        if existing != obj:
            raise ValueError(f"Sealed receipt differs: {name}")
    else:
        obj["utc"] = datetime.now(timezone.utc).isoformat()
        write_json(name, obj)


def verify(name):
    receipt = read_json(ROOT / name)
    for filename, expected in receipt["files"].items():
        if hash_file(ROOT / filename) != expected:
            raise ValueError(f"Sealed file changed: {filename}")
    return receipt


def pin_source():
    assert hash_file(ROOT / "PROTOCOL.md") == PROTOCOL
    for path, expected in SOURCE_PINS.items():
        assert hash_file(ROOT / path) == expected, path
    assert hash_file(FIELDS) == FIELDS_SHA
    stored = read_json(FIELDS)
    assert len(stored["names"]) == 37
    selected = sorted(set(NATIVE) & set(stored["names"]))
    assert len(selected) >= 23
    return {
        "external_sources": SOURCE_PINS,
        "feature_reconciliation_sha256": hash_file(RECONCILIATION),
        "feature_definition_sha256": FIELDS_SHA,
        "reused_common_definitions": {key: stored["definition"][key] for key in selected},
        "archived_features_omitted": sorted(set(stored["names"]) - set(selected)),
        "additional_native_features": sorted(set(NATIVE) - set(selected)),
        "start": "2013-01-01", "last_analysis_date": "2021-12-20", "reserved_from": "2022-01-01",
    }


def native_file(market, frame):
    return f"PREFIX_{market}_{frame}.parquet"


def roll(x, width, call="mean"):
    return getattr(pd.Series(x).rolling(width, min_periods=width), call)().to_numpy()


def lag(x, width=1):
    return np.concatenate((np.full(min(width, len(x)), np.nan), x[:-width]))


def divide(top, bottom):
    return np.divide(top, bottom, out=np.full(np.broadcast_shapes(np.shape(top), np.shape(bottom)), np.nan),
                     where=np.isfinite(bottom) & (bottom > 0))


@njit
def dema(values, adjacent, width):
    result = np.empty(len(values), dtype=np.float64)
    decay = 2.0 / (width + 1)
    first = second = np.nan
    for i, value in enumerate(values):
        if adjacent[i]:
            first = decay * value + (1 - decay) * first
            second = decay * first + (1 - decay) * second
        else:
            first = second = value
        result[i] = 2 * first - second
    return result


def ny_clock(t):
    local = pd.to_datetime(t * 60, unit="s", utc=True).tz_convert("America/New_York")
    angle = (local.hour.to_numpy() * 60 + local.minute.to_numpy()) * (2 * np.pi / 1_440)
    return np.sin(angle), np.cos(angle)


def native_features(base, frame, scheduled_adjacent=None):
    stamp = base["t"].astype(np.int64)
    price, hi, lo = (base[key] for key in ("bid_c", "bid_h", "bid_l"))
    complete = np.isfinite(price)
    contiguous = (np.diff(stamp) == frame) if scheduled_adjacent is None else scheduled_adjacent[1:]
    adjacent = np.r_[False, contiguous & complete[1:] & complete[:-1]]
    i = np.arange(len(price))
    age = i - np.maximum.accumulate(np.where(adjacent, -1, i)) + 1
    old_price = lag(price)
    tr = np.where(adjacent, np.maximum(hi, old_price) - np.minimum(lo, old_price), np.nan)
    unit = roll(tr, 20)
    macd = dema(price, adjacent, 12) - dema(price, adjacent, 24)
    k, d = _rads(price, adjacent).T
    span = np.where(age >= 21, roll(price, 21, "max") - roll(price, 21, "min"), np.nan)
    rads_ok = roll(span, 3, "sum") > 0
    rads_d_ok = roll(rads_ok.astype(float), 4, "min") == 1
    close_return = np.where(adjacent, 1e4 * np.log(price / old_price), np.nan)
    signal = {
        f"return_{width}_bps": np.where(age > width, 1e4 * np.log(price / lag(price, width)), np.nan)
        for width in (1, 3, 5, 12, 24)
    }
    signal["tr20_bps"] = divide(1e4 * unit, price)
    signal["tr5_tr20"] = divide(roll(tr, 5), unit)
    signal["source_spread_bps"] = divide(1e4 * (base["ask_c"] - price), price)
    signal["body_bps"] = 1e4 * np.log(price / base["bid_o"])
    signal["bar_range_bps"] = divide(1e4 * (hi - lo), price)
    signal["close_from_open_tr20"] = divide(price - base["bid_o"], unit)
    for width in (3, 12, 24):
        size = roll(hi, width, "max") - roll(lo, width, "min")
        signal[f"range{width}_tr20"] = np.where(age >= width, divide(size, unit), np.nan)
    signal["clock_sin"], signal["clock_cos"] = ny_clock(stamp)
    signal["span_expected"] = base["session_end"] - stamp + base["session_elapsed"]
    signal["contiguous_signal_bars"] = age.astype(float)
    if scheduled_adjacent is None:
        previous_complete = np.maximum.accumulate(np.where(complete, i, -1))
        previous = np.r_[-1, previous_complete[:-1]]
        signal["prior_clock_gap_minutes"] = np.where(previous >= 0, stamp - stamp[np.maximum(previous, 0)] - frame, np.nan)
    else:
        signal["prior_clock_gap_minutes"] = np.r_[np.nan, np.diff(stamp) - DAY_MINUTES]
    signal["minutes_since_open"] = base["session_elapsed"]
    signal["minutes_until_close"] = base["session_end"] - stamp
    signal["range_sofar_bps"] = divide(1e4 * (base["prefix_h"] - base["prefix_l"]), price)
    signal["move_from_session_open"] = divide(price - base["session_o"], unit)
    signal["opening_gap"] = divide(base["session_o"] - base["prev_c"], unit)
    signal["prior_session_position_unclipped"] = divide(price - base["prev_l"], base["prev_h"] - base["prev_l"])
    signal["closevol5_bps"] = np.sqrt(roll(close_return ** 2, 5))
    signal["macd"] = divide(macd, unit)
    signal["macd_change"] = divide(np.where(adjacent, macd - lag(macd), np.nan), unit)
    signal["rads_level"] = np.where(rads_ok, (k - 50) / 100, np.nan)
    signal["rads_gap"] = np.where(rads_d_ok, (k - d) / 100, np.nan)
    signal["ema174_distance"] = divide(price - _ema174(price, adjacent), unit)
    for name in ELAPSED_RAW:
        signal[name] = base[name]
    features = pd.DataFrame(signal, dtype=np.float32)
    features.loc[~complete, :] = np.nan
    meta = pd.DataFrame(
        {"t": stamp, "u": base["u"].astype(np.int64), "date_id": base["date_id"].astype(np.int32),
         "complete": complete, "session_elapsed": base["session_elapsed"].astype(np.int16)}
    )
    return pd.concat((meta, features), axis=1)


DAY_MINUTES = 1440


def observed_minutes(tape, start, stop):
    timestamp = np.arange(start, stop, dtype=np.int64) * MIN
    ix = tape.index.get_indexer(timestamp)
    supported = (ix >= 0) & tape.valid[ix.clip(0)]
    ix = ix.clip(0)
    if tape.market not in c.source.FX:
        supported &= tape.x["ask_open"][ix] > tape.x["bid_open"][ix]
    quote = np.column_stack(
        [tape.x[key][ix] for key in ("bid_open", "bid_high", "bid_low", "bid_close", "ask_close")]
    )
    quote[~supported] = np.nan
    return quote


def elapsed_features(closes):
    log = 1e4 * np.log(closes)
    returns = [log - lag(log, period) for period in (30, 60, 120)]
    realized = np.sqrt(roll((log - lag(log)) ** 2, 30, "sum"))
    return [*returns, realized]


def empty_base(length):
    result = np.empty(length, dtype=BASE_DTYPE)
    for key in result.dtype.names:
        result[key] = np.nan
    return result


def bar_rows(day, minute_quotes, elapsed, frame, previous):
    count = len(minute_quotes) // frame
    g = minute_quotes[:count * frame].reshape(count, frame, 5)
    offsets = np.arange(1, count + 1) * frame
    row = empty_base(count)
    row["session_elapsed"] = offsets
    row["t"] = day.open_minute + offsets
    row["u"] = row["t"] + 30
    row["date_id"] = day.date_id
    row["session_end"] = day.close_minute
    for key, vals in zip(
        ("bid_o", "bid_h", "bid_l", "bid_c", "ask_c"),
        (g[:, 0, 0], g[:, :, 1].max(axis=1), g[:, :, 2].min(axis=1), g[:, -1, 3], g[:, -1, 4]),
        strict=True,
    ):
        row[key] = vals
    clean = np.isfinite(g).all(axis=(1, 2))
    row["bid_c"][~clean] = np.nan
    row["session_o"] = minute_quotes[0, 0]
    row["prefix_h"] = np.maximum.accumulate(minute_quotes[:, 1])[offsets - 1]
    row["prefix_l"] = np.minimum.accumulate(minute_quotes[:, 2])[offsets - 1]
    row["prev_c"], row["prev_h"], row["prev_l"] = previous
    for key, values in zip(ELAPSED_RAW, elapsed, strict=True):
        row[key] = values[offsets - 1]
    return row


def daily_row(day, next_close, quote, elapsed, previous):
    row = empty_base(1)
    if quote is not None:
        row["bid_o"], row["bid_c"], row["ask_c"] = quote[0, 0], quote[-1, 3], quote[-1, 4]
        row["bid_h"], row["bid_l"] = day.high, day.low
        row["session_o"] = row["bid_o"]
        row["prefix_h"], row["prefix_l"] = day.high, day.low
        row["prev_c"], row["prev_h"], row["prev_l"] = previous
        for key, values in zip(ELAPSED_RAW, elapsed, strict=True):
            row[key] = values[-1]
    row["session_elapsed"] = day.close_minute - day.open_minute
    row["t"], row["u"], row["date_id"], row["session_end"] = day.close_minute, next_close, day.date_id, day.close_minute
    return row


def add_context(target, donor, frame):
    t = target.t.to_numpy()
    dt = donor.t.to_numpy()
    positions = np.flatnonzero(donor.complete.to_numpy())
    assert len(positions) > 0
    before = np.searchsorted(dt[positions], t, side="right") - 1
    src = positions[before.clip(0)]
    age = t - dt[src]
    matches = (before >= 0) & (age >= 0)
    if frame != 240:
        matches &= target.date_id.to_numpy() == donor.date_id.to_numpy()[src]
        matches &= age < 2 * HIGHER[frame]
    else:
        matches &= (age >= 0) & (age <= 4 * DAY_MINUTES)
    target["higher_t"] = np.where(matches, dt[src], -1)
    target["higher_age_minutes"] = np.where(matches, age, np.nan).astype(np.float32)
    for key in CONTEXT_RAW:
        target[f"higher_{key}"] = np.where(matches, donor[key].to_numpy()[src], np.nan)
    assert (target.higher_t <= target.t).all()
    return target


def endpoint(tape, times):
    position = tape.index.get_indexer((times - 1) * MIN)
    ix = position.clip(0)
    good = (position >= 0) & (times >= FLOOR) & (times < STOP) & tape.valid[ix]
    if tape.market not in c.source.FX:
        good &= (tape.x["ask_open"][ix] > tape.x["bid_open"][ix])
    bid = tape.x["bid_close"][ix]
    ask = tape.x["ask_close"][ix]
    return np.where(good, np.rint(tape.unit * bid) + np.rint(tape.unit * ask), np.nan)


def labels(tape, t, u):
    assert np.all((u == -1) | (u > t))
    assert np.all(t < STOP) and np.all(u < STOP)
    old, new = endpoint(tape, t), endpoint(tape, u)
    bps = (1e4 * np.log(new / old)).astype(np.float32)
    known = np.isfinite(old) & np.isfinite(new)
    return pd.DataFrame(
        {"t": t, "u": u, "up": np.where(known, new > old, np.nan).astype(np.float32),
         "abs10": np.where(known, np.abs(1e4 * np.log(new / old)) >= 10, np.nan).astype(np.float32),
         "delta_bps": bps, "endpoint_t": np.isfinite(old), "endpoint_u": np.isfinite(new)}
    )


def roster(market):
    sessions = c.days(market)
    q = qualified_rulers(market)[["session", "high", "low"]]
    return sessions.merge(q, how="left", on="session", validate="one_to_one").query("calendar_status not in @CLOSED").reset_index(drop=True)


def trace_prefix(base, features, frame, market):
    picks = np.flatnonzero(features.complete.to_numpy() & (features.t.to_numpy() >= START_2018))
    if len(picks) == 0:
        return {"market": market, "frame": frame, "status": "no supported development prefix"}
    available = np.flatnonzero(np.isin(base["t"], features.t.to_numpy()[picks[:600]]))
    t = int(base["t"][available[len(available) // 2]])
    right = np.searchsorted(base["t"], t, side="right")
    left = max(0, right - 350)
    local = base[left:min(right + 10, len(base))]
    truncated = local[:right - left]
    independent = native_features(truncated, frame).iloc[-1]
    perturbed = local.copy()
    for key in ("bid_o", "bid_h", "bid_l", "bid_c", "ask_c"):
        perturbed[key][right - left:] *= 1.4
    stress = native_features(perturbed, frame).iloc[right - left - 1]
    nums = [*NATIVE, *ELAPSED_RAW]
    np.testing.assert_allclose(independent[nums].to_numpy(float), stress[nums].to_numpy(float), rtol=0, atol=0, equal_nan=True)
    row = features.loc[features.t == t].iloc[0]
    one = row.return_1_bps
    if np.isfinite(one):
        assert base["t"][right - 2] == t - frame
        raw = 1e4 * np.log(base["bid_c"][right - 1] / base["bid_c"][right - 2])
        np.testing.assert_allclose(one, raw, rtol=1e-7, atol=1e-7)
    output = {
        "market": market, "frame": frame, "t_minute": t, "feature_bar_last_source_minute": t - 1,
        "mature_minute": int(row.u), "higher_source_close_minute": int(row.higher_t), "source_close_bid": float(base["bid_c"][right - 1]),
        "native_return_1_bps": float(one) if np.isfinite(one) else None, "prefix_perturbation_features": len(nums),
    }
    return output


def prepare(market):
    if (ROOT / f"SOURCE_{market}.json").exists():
        verify(f"SOURCE_{market}.json")
        return
    pin_source()
    tape = c.source.Tape(market)
    grid = roster(market)
    acc = {frame: [] for frame in FRAMES}
    previous = (np.nan, np.nan, np.nan)
    rows = list(grid.itertuples(index=False))
    for index, day in enumerate(rows):
        opens = day.open_minute
        closes = day.close_minute
        next_close = int(rows[index + 1].close_minute) if index + 1 < len(rows) and rows[index + 1].admitted else -1
        quote = observed_minutes(tape, opens, closes) if day.admitted else None
        if quote is not None:
            elapsed = elapsed_features(quote[:, 3])
            for frame in WIDTHS:
                acc[frame].append(bar_rows(day, quote, elapsed, frame, previous))
            new_previous = (quote[-1, 3], day.high, day.low)
        else:
            elapsed = None
            new_previous = (np.nan, np.nan, np.nan)
        acc[DAILY].append(daily_row(day, next_close, quote, elapsed, previous))
        previous = new_previous
    traces = []
    features = {}
    for frame in FRAMES:
        print("prepare", market, frame, flush=True)
        raw = np.concatenate(acc.pop(frame))
        assert np.all(np.diff(raw["t"]) > 0), (market, frame)
        if frame == DAILY:
            features[frame] = native_features(raw, frame, np.ones(len(raw), dtype=bool))
        else:
            features[frame] = native_features(raw, frame)
        if frame in (1, 5, 240):
            acc[frame] = raw
        if frame != DAILY:
            assert (features[frame].t <= raw["session_end"]).all()
    outputs = []
    candidates = {}
    # Keep untrimmed donor features while constructing all context views at their own as-of cutoffs.
    for frame in FRAMES:
        add_context(features[frame], features[HIGHER[frame]], frame)
    for frame in FRAMES:
        g = features.pop(frame)
        if frame == DAILY:
            g = g.loc[grid.admitted.to_numpy()]
        else:
            g = g.loc[g.minutes_until_close.ge(30) | (g.session_elapsed <= (g.date_id.map(grid.set_index("date_id").close_minute - grid.set_index("date_id").open_minute) - 30))]
        assert g.t.is_unique and (g.t >= FLOOR).all() and (g.t < STOP).all()
        if frame in (1, 5, 240):
            traces.append(trace_prefix(acc.pop(frame), g, frame, market))
        if frame in (1, DAILY):
            m = ((g.t < START_2017) & (g.u < CUT_2016)) | ((g.t >= START_2017) & (g.t < START_2018) & (g.u < CUT_2017))
            m &= g.u > g.t
            k = g.loc[m, ["t", "u"]]
            candidates[frame] = labels(tape, k.t.to_numpy(), k.u.to_numpy())
        output = native_file(market, frame)
        write_table(output, g.reset_index(drop=True))
        outputs.append(output)
    for frame, data in candidates.items():
        name = f"EARLY_LABELS_{market}_{frame}.parquet"
        write_table(name, data)
        outputs.append(name)
    output = f"PREFIX_TRACE_{market}.json"
    write_json(output, {"checks": traces, "calendar_expected": len(grid), "calendar_admitted": int(grid.admitted.sum())})
    outputs.append(output)
    seal(f"SOURCE_{market}.json", outputs, safe_tape=tape.receipt, features_only_after="2018-01-01",
         forward_labels_constructed=0)


if __name__ == "__main__":
    if sys.argv[1] == "register":
        seal("REGISTRATION.json", ("PROTOCOL.md", "build_transfer.py"), **pin_source())
    else:
        verify("REGISTRATION.json")
        prepare(sys.argv[1])
