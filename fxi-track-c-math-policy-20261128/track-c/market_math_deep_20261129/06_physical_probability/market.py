"""Causal market state and cutoff-safe labels for double-barrier scenarios."""

from functools import lru_cache

import common as upstream
import native_sources
import numpy as np
import pandas as pd
import project_features
import rulers
from numba import njit
from paths import first_mask

MARKETS = ("EURUSD", "GBPUSD", "USA500", "USTech")
FORECASTS = (15, 30, 60)
FRACTIONS = (.10, .20, .30, .20)
GEOMETRY = ("equal10", "equal20", "equal30", "tight")
fit_end = int(np.datetime64("2016-12-19", "D").astype(int))
gate_end = int(np.datetime64("2017-12-18", "D").astype(int))
forward_start = int(np.datetime64("2018-01-01", "D").astype(int))
last_day = int(np.datetime64("2021-12-20", "D").astype(int))
KEY = ["date_id", "t", "side", "geometry", "deadline"]
SOURCE_FIELDS = ["seen", "mid", "expected", "offset", "all_cost", "stop", "return15", "return60",
                 "v15", "v60", "eff15", "eff60", "native_body", "location", "range_used", "coverage"]
OSC = [f"archive_{n}" for n in project_features.MOMENTUM]


@lru_cache(maxsize=4)
def roster(market):
    frame = rulers.build(market).query("admitted").sort_values("date_id").reset_index(drop=True)
    assert frame.date_id.max() <= last_day
    return frame


def select_phase(frame, phase):
    if phase == "fit":
        return frame[frame.date_id.lt(fit_end)]
    if phase == "gate":
        return frame[frame.date_id.ge(gate_end - 365) & frame.date_id.lt(gate_end) & frame.year.eq(2017)]
    if phase == "forward":
        return frame[frame.date_id.ge(forward_start)]
    raise ValueError(phase)


def positions(day):
    base = 15 * (1 + int(day.date_id) % 4)
    return np.arange(base, day.flatten_minute - day.open_minute - 60 + 1, 60, dtype=np.int64)


def ruler(day, market):
    return day.bid_only if market == "GBPUSD" else day.adr


@njit
def returns(a, t, window):
    if t < window or not np.isfinite(a[t-window, 0]):
        return np.nan, np.nan, np.nan
    previous = .5 * (a[t-window, 0] + a[t-window, 4])
    origin = previous
    total = 0.
    travel = 0.
    for j in range(t-window, t):
        if not np.isfinite(a[j, 0]):
            return np.nan, np.nan, np.nan
        price = .5 * (a[j, 3] + a[j, 7])
        step = 1e4 * np.log(price / previous)
        total += step**2
        travel += abs(step)
        previous = price
    delta = 1e4 * np.log(previous / origin)
    return delta, total / window, delta / travel if travel > 0 else 0.


@njit
def inputs(a, executable, ts, adr, increment, rate, fee):
    state = np.full((2*len(ts), 16), np.nan)
    state[:, 0] = 0.
    extrema_hi, extrema_lo, seen = -np.inf, np.inf, 0
    prev_t = 0
    for k in range(len(ts)):
        t = ts[k]
        for j in range(prev_t, t):
            if np.isfinite(a[j, 0]):
                extrema_hi = max(extrema_hi, a[j, 1])
                extrema_lo = min(extrema_lo, a[j, 2])
                seen += 1
        prev_t = t
        if not np.isfinite(a[t-5:t]).all():
            continue
        mid = .5 * (a[t-1, 3]+a[t-1, 7])
        hi, lo = a[t-5:t, 1].max(), a[t-5:t, 2].min()
        location = 2*(a[t-1, 3]-lo)/(hi-lo)-1 if hi > lo else 0.
        body = 1e4*np.log(a[t-1, 3]/a[t-5, 0])
        r15, v15, e15 = returns(a, t, 15)
        r60, v60, e60 = returns(a, t, 60)
        for i in range(2):
            side = 1 if i == 0 else -1
            mark = executable[i, t-1, 1]
            expected = -executable[1-i, t-1, 1]
            spread = side * 1e4 * np.log(mark/expected)
            stop = executable[i, t-5:t, 2].min() - increment
            costs = -spread + 2e4 * (rate + fee/mid)
            row = state[2*k+i]
            row[0] = 1.
            row[1], row[2], row[3], row[4], row[5] = mid, expected, spread, costs, stop
            row[6], row[7], row[8], row[9] = side*r15, side*r60, v15, v60
            row[10], row[11], row[12], row[13] = side*e15, side*e60, side*body, side*location
            row[14] = (extrema_hi-extrema_lo)/adr if seen == t and adr > 0 else np.nan
            row[15] = seen/t
    return state


@njit
def label_scenarios(executable, ts, side, expiry, width_bps, stop, tight):
    labels = np.zeros(len(ts), dtype=np.uint8)
    for i in range(len(ts)):
        t, sd = ts[i], side[i]
        x = executable[0 if sd == 1 else 1]
        start = t+1
        paid = x[start, 6]
        if not np.isfinite(paid):
            continue
        favorable = paid * np.exp(sd*width_bps[i]/1e4)
        lower = stop[i] if tight[i] else paid*np.exp(-sd*width_bps[i]/1e4)
        if x[start, 0] <= lower:
            labels[i] = 2
        else:
            assert favorable > lower
            labels[i] = first_mask(x, start, t+expiry[i], favorable, lower)
    return labels


def roster_input(day, scale, prices, execution, increment, fee_rate, fee):
    t = positions(day)
    base = pd.DataFrame(inputs(prices, execution, t, scale, increment, fee_rate, fee), columns=SOURCE_FIELDS)
    base["date_id"] = np.int32(day.date_id)
    base["year"] = np.int16(day.year)
    base["t"] = np.repeat(t, 2).astype("int16")
    base["side"] = np.tile([1, -1], len(t)).astype("int8")
    base["decision"] = day.open_minute + base.t
    base["adr"] = scale
    base["primary_adr"] = day.adr
    base["left"] = (day.flatten_minute - base.decision).astype("int16")
    base["progress"] = (base.t / (day.close_minute - day.open_minute)).astype("float32")
    base["seen"] = base.seen.eq(1)
    base["issued"] = base.seen & base.adr.gt(0)
    if len(base):
        np.testing.assert_array_equal(base.decision.to_numpy(), day.open_minute+base.t.to_numpy())
        assert base.left.ge(60).all()
    return base


def expand(base, basis, possible_only=False):
    ids = (1,) if basis.startswith("NQ") else range(4)
    pieces = []
    for g in ids:
        width = 1e4 * np.log1p(FRACTIONS[g]*base.adr/base.mid)
        lower = width if g < 3 else -base.side*1e4*np.log(base.stop/base.expected)
        valid = base.issued if g < 3 else base.issued & lower.between(.10*width,.75*width)
        current = base.loc[valid] if possible_only else base
        for horizon in FORECASTS:
            pieces.append(current.assign(geometry=np.int8(g), deadline=np.int8(horizon), above=width,
                                         below=lower, scenario=valid))
    out = pd.concat(pieces, ignore_index=True)
    assert not out.duplicated(KEY).any()
    return out


def masks(frame, execution, include_supported=True):
    if not include_supported:
        return np.zeros(len(frame), dtype=np.uint8)
    on = frame.scenario.to_numpy()
    out = np.zeros(len(frame), dtype=np.uint8)
    data = frame.loc[on]
    out[on] = label_scenarios(execution, data.t.to_numpy(int), data.side.to_numpy(int),
                              data.deadline.to_numpy(int), data.above.to_numpy(float), data.stop.to_numpy(float),
                              data.geometry.eq(3).to_numpy())
    return out


def with_indicators(base, market, native):
    if native:
        base[OSC] = np.nan
        base["indicator_match"] = False
    else:
        observed, matched = project_features.lookup(market, 5, base.decision.to_numpy(), base.side.to_numpy(),
                                                    project_features.MOMENTUM)
        base[OSC] = observed.to_numpy()
        base["indicator_match"] = matched
    return base


def guard_roll(day):
    date = pd.Timestamp(day)
    if date.month not in (3, 6, 9, 12):
        return False
    first = date.replace(day=1)
    third_friday = first + pd.Timedelta(days=(4-first.weekday()) % 7 + 14)
    return third_friday-pd.Timedelta(days=10) <= date <= third_friday


@lru_cache(maxsize=1)
def native_tape():
    quotes, receipt = native_sources.bars("NQ")
    days = roster("USTech").copy()
    days = days[days.open_minute.ge(quotes.index[0]-1440) & days.close_minute.le(quotes.index[-1]+1)].copy()
    width = []
    for day in days.itertuples(index=False):
        interval = quotes.loc[day.open_minute:day.close_minute-1]
        ok = len(interval) == day.close_minute-day.open_minute
        width.append(interval.high.max()-interval.low.min() if ok else np.nan)
    days["adr"] = pd.Series(width, index=days.index).shift(1).rolling(14, min_periods=14).mean()
    days = days.loc[~days.session.map(guard_roll)]
    return quotes, days, receipt


def native_day(tape, day, pad):
    target = np.arange(day.open_minute, day.close_minute)
    raw = tape.reindex(target)[["open", "high", "low", "close"]].to_numpy()
    o, h, l, c = raw.T
    a = np.column_stack((raw, raw))
    e = np.stack((np.column_stack((o-pad,c-pad,l-pad,l-pad,h-pad,h-pad,o+pad)),
                  np.column_stack((-o-pad,-c-pad,-h-pad,-h-pad,-l-pad,-l-pad,-o+pad))))
    return a, e


def provider(market, basis):
    if basis.startswith("NQ"):
        tape, days, receipt = native_tape()
        pad = .375 if basis == "NQ_padded" else 0.
        return days, lambda d: native_day(tape, d, pad), (.25, 0., .305 if pad else 0.), receipt
    tape = upstream.source.Tape(market)
    inc, _, rate, fee = upstream.source.numbers(market)
    return roster(market), lambda d: upstream.source.market_day(tape, d.open_minute, d.close_minute), (
        inc, rate, fee
    ), tape.receipt


def build(market, basis, phases, fit=False):
    days, tape, costs, receipt = provider(market, basis)
    raw, labels, verified = [], [], []
    for phase in phases:
        for day in select_phase(days, phase).itertuples(index=False):
            a, ex = tape(day)
            base = roster_input(day, ruler(day, market), a, ex, *costs)
            if fit and len(base):
                base["mature_var"] = np.repeat([59*returns(a, t+60, 59)[1] for t in positions(day)], 2)
                scenario = expand(base, basis, possible_only=True)
                if len(scenario):
                    values = masks(scenario, ex)
                    labels.append(scenario[KEY].assign(mask=values))
            if len(verified) < 2 and len(base) and base.issued.any():
                k = int(np.flatnonzero(base.issued)[-1])
                q = base.iloc[k]
                age = int(q.t)
                a_prefix, ex_prefix = a[:age], ex[:, :age]
                independent = inputs(a_prefix, ex_prefix, positions(day)[positions(day) <= age],
                                     q.adr, *costs)[-2 if q.side == 1 else -1]
                np.testing.assert_allclose(independent, base.loc[k, SOURCE_FIELDS].to_numpy(float), atol=1e-11,
                                           equal_nan=True)
                verified.append({"date": day.session, "side": int(q.side), "minute": int(q.decision),
                                 "last_completed": int(q.decision)-1, "preceding_source_bid_ask_close": a[age-1, [3, 7]].tolist(),
                                 "mid": float(q.mid), "as_of_fee_and_spread_bps": float(q.all_cost),
                                 "as_of_offset_bps": float(q.offset), "fixed_stop_signed": float(q.stop),
                                 "available_prefix_reproduced": True})
            raw.append(base)
    assert raw
    base = with_indicators(pd.concat(raw, ignore_index=True), market, basis.startswith("NQ"))
    label = pd.concat(labels, ignore_index=True) if labels else pd.DataFrame(columns=KEY + ["mask"])
    return base, label, receipt, verified


def grade(market, basis, forecast):
    days, tape, _, receipt = provider(market, basis)
    by_day = days.set_index("date_id", drop=False)
    data = np.zeros(len(forecast), dtype=np.uint8)
    traces = []
    for date_id, frame in forecast.groupby("date_id", sort=False):
        day = by_day.loc[date_id]
        base, quotes = tape(day)
        eligible = frame.scenario
        x = frame.loc[eligible].copy()
        if not x.empty:
            t = x.t.to_numpy(int)
            midpoint = .5*(base[t-1, 3]+base[t-1, 7])
            np.testing.assert_allclose(midpoint, x.mid, atol=1e-10)
        data[frame.index.to_numpy()] = masks(frame, quotes)
        if len(traces) < 2 and len(x):
            candidates = x.loc[data[x.index.to_numpy()] > 0]
            if not candidates.empty:
                q = candidates.iloc[0]
                t = int(q.t)
                i = 0 if q.side == 1 else 1
                paid = float(q.side*quotes[i, t+1, 6])
                traces.append({"date": day.session, "side": int(q.side), "geometry": int(q.geometry),
                               "utc_decision": int(q.decision), "utc_paid_opening": int(q.decision)+1,
                               "source_raw_open_bid_ask": base[t+1, [0, 4]].tolist(),
                               "paid": paid, "source_mark": float(q.side*quotes[i, t+1, 0]),
                               "favorable_width_bps": float(q.above), "deadline": int(q.deadline),
                               "mask": int(data[q.name])})
    return forecast[KEY].assign(mask=data), receipt, traces
