"""Pinned tape, native bars, strictly causal features, and split endpoint access."""
import os
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env] = "1"
import json
import sys
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit

ROOT = Path(__file__).resolve().parent
LANE = ROOT.parent.parent
WAVE = LANE / "market_math_wave1_20261129"
OLD = LANE / "adr_leg_experiment_20261129_r2"
EVIDENCE = LANE.parent.parent
FACTS = LANE / "market_math_research_agenda_20261129"
AGENDA = LANE / "market_math_research_agenda_shopster_20261129"
REPO = Path("H:/FX-Index-Research")
sys.path.insert(0, str(OLD))
import leg_sources as source
from panel_market import Tape
from fx_index.fast_trend_sweep import _rads

MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
FRAMES = (1, 15, 60, 1440)
HORIZONS = {1: (1, 60), 15: (15, 60), 60: (60,), 1440: (0,)}
START = "2013-01-01"
LAST = "2021-12-20"
TRAIN, CAL, OUT = 0, 1, 2
MILLIS = 60_000


def minute(date):
    return int(pd.Timestamp(date, tz="UTC").timestamp()) // 60


FIT_CUT = minute("2016-12-19")
CAL_FIRST = minute("2017-01-01")
CAL_CUT = minute("2017-12-18")
OUT_FIRST = minute("2018-01-01")
END = minute("2021-12-21")
FRAME_LABELS = {1: "1m", 15: "15m", 60: "60m", 1440: "1D"}

# Native bar arrays have a calendar index and never drop a scheduled price hole.
START_M, END_M, SESSION, OPEN, HIGH, LOW, CLOSE, SPREAD, DAY_RANGE, DAY_MOVE, PREV_POS, OPEN_GAP, FRACTION = range(13)

TIME = ("phase", "phase_sin", "phase_cos", "phase_sin2", "phase_cos2", "weekday_sin", "weekday_cos",
        "log_mins_left", "log_session_length", "log_clock_gap", "log_horizon", "closing_spread")
VOL = ("rv5", "rv12", "rv24", "atr5", "atr14", "atr20", "atr_ratio5_20",
       "range3_bps", "range12_bps", "range24_bps", "range_today_bps", "abs_from_open",
       "adr14_bps", "complete_native_minutes", "log_contiguous_closes")
ABS_LAGS = tuple(f"abs_r{j}" for j in range(1, 6))
SIGNED_LAGS = tuple(f"r{j}" for j in range(1, 6))
FIELDS = ("cc", "body", "upper", "lower", "close_location")
SHAPE = ("net3", "abs_sum3", "rv3", "mean_body3", "mean_uw3", "mean_lw3", "mean_cl3", "max_wick_body3")
TUPLES = tuple(f"{field}_{j}" for j in range(1, 4) for field in FIELDS)
OSC = ("ret12", "ret24", "from_open", "prior_position", "opening_gap", "macd_norm",
       "macd_change_norm", "rads_k_center", "rads_gap", "ema174_distance_norm")
COLUMNS = (*TIME, *VOL, *ABS_LAGS, *SIGNED_LAGS, *SHAPE, *TUPLES, *OSC)
KEYS = ("day", "year", "decision", "entry_minute", "mark_minute", "maturity", "elapsed_minutes",
        "start_last_bar", "core", "morphology", "ohlc", "osc_ready", "adr_ready")
ARMS = {
    "clock": TIME, "unsigned": TIME + VOL + ABS_LAGS,
    "signed": TIME + VOL + ABS_LAGS + SIGNED_LAGS,
    "sign_null": TIME + VOL + ABS_LAGS + SIGNED_LAGS,
    "bag": TIME + VOL + SHAPE + TUPLES,
    "ordered": TIME + VOL + SHAPE + TUPLES,
    "order_null": TIME + VOL + SHAPE + TUPLES,
    "indicator_path": TIME + VOL + ABS_LAGS + SIGNED_LAGS + OSC,
}


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def save_json(path, data):
    with Path(path).open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def seal(name, files, **extra):
    hashes = {Path(p).name: digest(p) for p in files}
    if len(hashes) != len(files):
        raise ValueError("Duplicate receipt artifact names")
    save_json(ROOT / name, {
        "files": hashes, "utc": datetime.now(timezone.utc).isoformat(), **extra,
    })


def verify(name):
    receipt = load(ROOT / name)
    for filename, expected in receipt["files"].items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Receipt hash mismatch {name} {filename}")
    return receipt


def source_files():
    return [
        OLD / "DELIVERY.json", OLD / "leg_sources.py",
        *(OLD / f"SESSIONS_{market}.parquet" for market in MARKETS),
        LANE / "multi_market_ew" / "panel_market.py",
        LANE / "multi_market_ew" / "SOURCES.json",
        WAVE / "DELIVERY.json", WAVE / "MAGNITUDE_forward.csv", WAVE / "RESULTS_REVIEW.md",
        AGENDA / "EXPERIMENTS_01_20.csv", FACTS / "FACTS.md",
        ROOT.parent / "BRIEF.md", ROOT.parent / "SOURCE_MAP.md",
        EVIDENCE / "fxi-track-c-feature-handoff-20261129" / "INDICATOR_SOURCES.md",
        EVIDENCE / "fxi-entry-clock-and-proxy-validation-20261127" / "track-b" / "supplement"
        / "feature-support" / "02_FEATURE_AXIS.json",
        REPO / "fx_index" / "fast_trend_sweep.py",
    ]


def bind_sources():
    files = source_files()
    seals = {str(path): digest(path) for path in files}
    original = load(OLD / "DELIVERY.json")["files"]
    for market in MARKETS:
        path = OLD / f"SESSIONS_{market}.parquet"
        assert seals[str(path)] == original[path.name]
    wave_hashes = load(WAVE / "DELIVERY.json")["files"]
    for name in ("MAGNITUDE_forward.csv", "RESULTS_REVIEW.md"):
        assert seals[str(WAVE / name)] == wave_hashes[name]
    save_json(ROOT / "INPUTS.json", seals)


def verify_sources():
    bound = load(ROOT / "INPUTS.json")
    for path in source_files():
        if digest(path) != bound[str(path)]:
            raise ValueError(f"Pinned input changed {path}")


def sessions(market):
    path = OLD / f"SESSIONS_{market}.parquet"
    assert digest(path) == load(OLD / "DELIVERY.json")["files"][path.name]
    table = pq.read_table(path, use_threads=False).to_pandas()
    assert table.session.is_unique and table.session.is_monotonic_increasing
    assert table.session.between(START, LAST).all()
    table["calendar_break"] = (~table["admitted"] & ~table["calendar_status"].isin(
        ["documented_closed", "exchange_cash_closed", "exchange_early_close"])).cumsum()
    admitted = table.loc[table.admitted].reset_index(drop=True)
    assert (admitted.close_minute.diff().dropna() > 0).all()
    assert (admitted.open_minute < admitted.close_minute).all()
    return admitted


def market_bars(tape, calendar):
    chunks = {frame: [] for frame in FRAMES}
    previous_close, previous_high, previous_low = np.nan, np.nan, np.nan
    for index, row in enumerate(calendar.itertuples(index=False)):
        if index == 0 or row.calendar_break != calendar.calendar_break.iat[index - 1]:
            previous_close = previous_high = previous_low = np.nan
        quotes, _ = source.market_day(tape, int(row.open_minute), int(row.close_minute))
        bo, bh, bl, bc, ao, ah, al, ac = quotes.T
        opening, high, low, close = (bo + ao) / 2, (bh + ah) / 2, (bl + al) / 2, (bc + ac) / 2
        spread = 10_000 * (ac - bc) / close
        day_high, day_low = np.maximum.accumulate(high), np.minimum.accumulate(low)
        day_range = 10_000 * np.log(day_high / day_low)
        day_move = 10_000 * np.log(close / opening[0])
        previous_width = previous_high - previous_low
        if previous_width > 0:
            previous_pos = (close - previous_low) / previous_width - .5
        else:
            previous_pos = np.full(len(close), np.nan)
        opening_gap = 10_000 * np.log(opening[0] / previous_close)
        for frame in FRAMES:
            width = len(close) if frame == 1440 else frame
            count = len(close) // width
            ends = np.arange(1, count + 1) * width
            if not len(ends):
                continue
            indexes = ends - 1
            complete = np.isfinite(close[:count * width]).reshape(count, width)
            chunks[frame].append(np.column_stack((
                row.open_minute + ends - width, row.open_minute + ends,
                np.full(count, index), opening[ends - width],
                high[:count * width].reshape(count, width).max(1),
                low[:count * width].reshape(count, width).min(1),
                close[indexes], spread[indexes], day_range[indexes], day_move[indexes],
                previous_pos[indexes], np.full(count, opening_gap), complete.mean(1),
            )))
        previous_close, previous_high, previous_low = close[-1], day_high[-1], day_low[-1]
    return {frame: np.concatenate(parts) for frame, parts in chunks.items()}


def clocks(bars, calendar, frame, horizon):
    at = bars[:, END_M].astype("int64")
    idx = bars[:, SESSION].astype("int64")
    day = calendar.date_id.to_numpy()[idx]
    open_minute = calendar.open_minute.to_numpy()[idx]
    close_minute = calendar.close_minute.to_numpy()[idx]
    if frame == 1440:
        entry = at - 1
        next_close = np.r_[at[1:], END + 1]
        mark = next_close - 1
        maturity = next_close
        use = maturity < END
    else:
        entry = at + 1
        mark = entry + horizon
        maturity = mark + 1
        offset = at - open_minute
        use = (maturity <= close_minute) & (maturity < END)
        if frame == 1:
            use &= (offset % 11 == day % 11) | (offset % 15 == 0)
    role = np.full(len(at), -1, np.int8)
    role[(at >= minute(START)) & (maturity < FIT_CUT)] = TRAIN
    role[(at >= CAL_FIRST) & (maturity < CAL_CUT)] = CAL
    role[(day >= OUT_FIRST // 1440) & (day <= minute(LAST) // 1440)] = OUT
    use &= role >= 0
    select = np.flatnonzero(use)
    rows = pd.DataFrame({
        "day": day[use].astype("int32"), "year": calendar.year.to_numpy()[idx[use]].astype("int16"),
        "decision": at[use], "entry_minute": entry[use], "mark_minute": mark[use], "maturity": maturity[use],
        "elapsed_minutes": (mark[use] - entry[use]).astype("int32"),
        "start_last_bar": bars[use, START_M].astype("int64"), "role": role[use],
    })
    assert rows.decision.is_unique and rows.decision.is_monotonic_increasing
    assert (rows.mark_minute < rows.maturity).all() and (rows.maturity < END).all()
    return rows, select


@njit
def simple_indicators(close, connected):
    n = len(close)
    macd = np.full(n, np.nan)
    ema174 = np.full(n, np.nan)
    run = np.zeros(n, np.int32)
    e12 = e24 = e2_12 = e2_24 = ema = 0.
    for i in range(n):
        x = close[i]
        if not np.isfinite(x):
            continue
        if not connected[i]:
            e12 = e24 = e2_12 = e2_24 = ema = x
            run[i] = 1
        else:
            e12 += 2. / 13. * (x - e12)
            e24 += 2. / 25. * (x - e24)
            e2_12 += 2. / 13. * (e12 - e2_12)
            e2_24 += 2. / 25. * (e24 - e2_24)
            ema += 2. / 175. * (x - ema)
            run[i] = run[i-1] + 1
        if run[i] >= 21:
            macd[i] = (2. * e12 - e2_12) - (2. * e24 - e2_24)
        if run[i] >= 174:
            ema174[i] = ema
    return macd, ema174, run


def past(values, distance):
    return pd.Series(values, copy=False).shift(distance).to_numpy()


def rolled(values, width, measure):
    window = pd.Series(values, copy=False).rolling(width, min_periods=width)
    return getattr(window, measure)().to_numpy()


def signed_return(a, b):
    return 10000. * np.log(a / b)


def price_features(bars, calendar, select, rows):
    idx = bars[:, SESSION].astype("int32")
    open_m = calendar.open_minute.to_numpy()[idx[select]]
    close_m = calendar.close_minute.to_numpy()[idx[select]]
    length = close_m - open_m
    phase = (rows.decision.to_numpy() - open_m) / length
    weekday = (rows.day.to_numpy() + 3) % 7
    opening, high, low, close = bars[:, OPEN], bars[:, HIGH], bars[:, LOW], bars[:, CLOSE]
    calendar_ok = np.r_[False, np.diff(calendar.calendar_break.to_numpy()[idx]) == 0]
    previous = np.r_[np.nan, close[:-1]]
    connected = calendar_ok & np.isfinite(previous) & np.isfinite(close)
    returns = np.where(connected, signed_return(close, previous), np.nan)
    time = [
        phase, np.sin(2*np.pi*phase), np.cos(2*np.pi*phase),
        np.sin(4*np.pi*phase), np.cos(4*np.pi*phase), np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7),
        np.log1p(close_m - rows.decision.to_numpy()), np.log(length),
        np.log1p(np.r_[0., np.diff(bars[:, END_M])][select]), np.log1p(rows.elapsed_minutes.to_numpy()),
        bars[select, SPREAD],
    ]
    macd, ema174, run = simple_indicators(close, connected)
    rads = _rads(np.nan_to_num(close, nan=0.), connected)
    tr = np.where(connected, signed_return(np.maximum(high, previous), np.minimum(low, previous)), np.nan)
    atr = {w: rolled(tr, w, "mean")[select] for w in (5, 14, 20)}
    ranges = [np.where(run[select] >= w,
                       signed_return(rolled(high, w, "max")[select], rolled(low, w, "min")[select]),
                       np.nan)
              for w in (3, 12, 24)]
    atr20 = np.where(atr[20] > 0, atr[20], np.nan)
    adr = calendar.adr.to_numpy()[idx[select]]
    adr_bps = 10_000 * np.log1p(adr / close[select])
    vol = [
        *(np.sqrt(rolled(returns**2, w, "mean")[select]) for w in (5, 12, 24)),
        atr[5], atr[14], atr[20], atr[5] / atr20, *ranges, bars[select, DAY_RANGE],
        np.abs(bars[select, DAY_MOVE]), adr_bps, bars[select, FRACTION], np.log1p(run[select]),
    ]
    wick = high - low
    location = np.divide(close - low, wick, out=np.full(len(close), .5), where=wick > 0.) - .5
    location[~np.isfinite(wick)] = np.nan
    body = signed_return(close, opening)
    upper = signed_return(high, np.maximum(opening, close))
    lower = signed_return(np.minimum(opening, close), low)
    past_returns = [past(returns, w)[select] if w else returns[select] for w in range(5)]
    morphology = np.stack([
        np.column_stack([v[select] if w == 0 else past(v, w)[select]
                         for v in (returns, body, upper, lower, location)])
        for w in (2, 1, 0)
    ], axis=1)
    shapes = [
        morphology[:, :, 0].sum(1), np.abs(morphology[:, :, 0]).sum(1),
        np.sqrt((morphology[:, :, 0]**2).mean(1)),
        *(morphology[:, :, j].mean(1) for j in (1, 2, 3, 4)),
        (np.abs(morphology[:, :, 1]) + morphology[:, :, 2] + morphology[:, :, 3]).max(1),
    ]
    to_atr = 10_000. / (close[select] * atr20)
    oscillator = [
        np.where(run[select] >= 13, signed_return(close[select], past(close, 12)[select]), np.nan),
        np.where(run[select] >= 25, signed_return(close[select], past(close, 24)[select]), np.nan),
        bars[select, DAY_MOVE], bars[select, PREV_POS], bars[select, OPEN_GAP],
        macd[select] * to_atr, (macd[select] - past(macd, 1)[select]) * to_atr,
        (rads[select, 0] - 50.) / 100., (rads[select, 0] - rads[select, 1]) / 100.,
        (close[select] - ema174[select]) * to_atr,
    ]
    matrix = np.column_stack([
        *time, *vol, *[np.abs(v) for v in past_returns], *past_returns, *shapes,
        morphology.reshape(-1, len(TUPLES)), *oscillator,
    ]).astype("float32")
    assert matrix.shape == (len(rows), len(COLUMNS))
    rows["core"] = np.isfinite(np.column_stack(past_returns)).all(1)
    rows["morphology"] = np.isfinite(morphology).all(axis=(1, 2))
    rows["ohlc"] = np.isfinite(high[select]) & np.isfinite(low[select])
    rows["osc_ready"] = np.isfinite(oscillator[5]) & np.isfinite(oscillator[8])
    rows["adr_ready"] = np.isfinite(adr_bps)
    return pd.DataFrame(matrix, columns=COLUMNS)


def target(tape, rows, frame, phase):
    completed = rows.maturity.to_numpy()
    if phase == OUT:
        assert (ROOT / "FORECAST_LOCK.json").is_file()
        assert rows.day.between(OUT_FIRST // 1440, minute(LAST) // 1440).all()
    elif phase == CAL:
        assert ((rows.decision >= CAL_FIRST) & (completed < CAL_CUT)).all()
    else:
        assert phase == TRAIN and (completed < FIT_CUT).all()
    assert (completed < END).all()
    pair = []
    event = []
    for name in ("entry_minute", "mark_minute"):
        q = rows[name].to_numpy(dtype="int64") * MILLIS
        if frame != 1440:
            bid, ask, _, tick = tape.opens(q)
        else:
            index = tape.index.get_indexer(q)
            owner = index.clip(0)
            ok = (index >= 0) & tape.valid[owner]
            if tape.market not in source.FX:
                ok &= tape.x["ask_open"][owner] > tape.x["bid_open"][owner]
            bid, ask = (np.where(ok, tape.x[side + "_close"][owner], np.nan) for side in ("bid", "ask"))
            tick = np.full(len(bid), np.nan)
        pair.extend([bid, ask])
        event.append(tick)
    eb, ea, mb, ma = pair
    entry, mark = (eb + ea) / 2., (mb + ma) / 2.
    # Quotes have a verified instrument grid. Integer sums give exact touches and flats.
    entry_sum = np.rint(eb * tape.unit) + np.rint(ea * tape.unit)
    mark_sum = np.rint(mb * tape.unit) + np.rint(ma * tape.unit)
    move = signed_return(mark_sum, entry_sum)
    good = np.isfinite(move)
    direction = np.where(good, 1 + np.sign(mark_sum - entry_sum), -1).astype("int8")
    long_move, short_move = signed_return(mb, ea), signed_return(eb, ma)
    quote_direction = np.where(good, np.where(mb > ea, 2, np.where(ma < eb, 0, 1)), -1).astype("int8")
    assert not ((quote_direction == 2) & (direction != 2)).any()
    assert not ((quote_direction == 0) & (direction != 0)).any()
    return pd.DataFrame({
        "entry_seen": np.isfinite(entry), "mark_seen": np.isfinite(mark),
        "entry_bid": eb, "entry_ask": ea, "mark_bid": mb, "mark_ask": ma,
        "entry_tick_ms": event[0], "mark_tick_ms": event[1], "direction": direction,
        "quote_direction": quote_direction, "move_bps": move, "abs_bps": np.abs(move),
        "quote_long_bps": long_move, "quote_short_bps": short_move,
    })


def audit_prefix(tape, calendar, frame, horizon, bars, rows, positions, full):
    want = rows.role.eq(OUT) & rows.core & rows.year.eq(2018) & (
        rows.decision >= minute("2018-04-02"))
    if not want.any():
        want = rows.role.eq(OUT) & np.isfinite(bars[positions, CLOSE])
    if not want.any():
        return {"market": tape.market, "frame": FRAME_LABELS[frame],
                "horizon": horizon, "status": "no admitted validation close"}
    row_index = np.flatnonzero(want.to_numpy())[0]
    row = rows.iloc[[row_index]].copy()
    j = positions[row_index]
    prefix = bars[:j + 1]
    rebuilt = price_features(prefix, calendar, np.array([j]), row)
    np.testing.assert_allclose(rebuilt.iloc[0], full.iloc[row_index], atol=2e-5, rtol=1e-6, equal_nan=True)
    start, end = int(bars[j, START_M]), int(bars[j, END_M])
    quote, _ = source.market_day(tape, start, end)
    assert end == int(row.decision.iat[0])
    assert float((quote[-1, 3] + quote[-1, 7]) / 2.) == bars[j, CLOSE]
    names = ("r1", "r3", "rv5", "macd_norm", "rads_gap")
    sample = {name: float(rebuilt.at[0, name]) if np.isfinite(rebuilt.at[0, name]) else None for name in names}
    return {
        "market": tape.market, "frame": FRAME_LABELS[frame], "horizon": horizon,
        "native_bar_start_minute": start, "decision_minute": end, "last_source_minute": end - 1,
        "last_bid_close": float(quote[-1, 3]), "last_ask_close": float(quote[-1, 7]),
        "max_checked_feature_difference": float(np.nanmax(np.abs(rebuilt.iloc[0] - full.iloc[row_index]))),
        "n_raw_values": len(COLUMNS), "matched_fields": list(COLUMNS), "examples": sample,
    }
