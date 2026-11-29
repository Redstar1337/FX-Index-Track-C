"""Past-only features on all complete bars, independent of family triggers."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numba import njit

from . import hma_feature_math as math
from . import sleeve_replay as curves
from .adx import ADX_BAND_MULTIPLIERS
from .dynamic_sleeves import _session_flags, source_reference
from .fast_trend_sweep import _rads
from .futures_costs import CONTRACTS, SCENARIOS, FuturesExecution
from .shopster_geometry import pivots
from .shopster_stochastic_completion import _ema174 as registered_ema174
from .track_b_calendar import overlaps_roll
from .track_b_sources import END, FX, NY, PROXY, complete_bars, lookup, session_at, utc
from .zlag_sma9_study import _dema, _indicators, _starts


GROUPS = ("price", "day_range", "stochastic", "shopster_momentum", "shopster_geometry",
          "fast_trend", "hma", "round", "context")
CONTEXT_WIDTHS = (1, 3, 5, 15, 30, 60)
SIGNED = np.array([1., -1.], dtype=np.float32)


@dataclass(slots=True)
class Fields:
    rows: int
    values: dict = field(default_factory=dict)
    dictionary: dict = field(default_factory=dict)

    def put(self, name, x, group, formula, lookback, units, *, signed=False, basis="completed signal Bid",
            support="finite operands and positive scale when divided", known="signal bar close"):
        x = np.asarray(x, dtype=np.float32)
        mirrored = x.ndim == 2
        if x.shape not in ((self.rows,), (self.rows, 2)) or name in self.values:
            raise ValueError(f"Invalid or duplicate feature: {name}")
        self.values[name] = x
        self.dictionary[name] = {
            "group": group, "formula": formula, "lookback": lookback, "units": units,
            "price_basis": basis, "available_at": known, "support": support,
            "side": "directional pair" if mirrored else ("multiply by position sign" if signed else "unsigned"),
            "missing": "NaN plus finite-value support mask; observed zero is retained",
        }

    def matrix(self, names):
        result = np.empty((self.rows, 2, len(names)), dtype=np.float32)
        for i, name in enumerate(names):
            value = self.values[name]
            if value.ndim == 2:
                result[:, :, i] = value
            elif self.dictionary[name]["side"] == "unsigned":
                result[:, :, i] = value[:, None]
            else:
                result[:, :, i] = value[:, None] * SIGNED
        return result

    def names(self, *groups):
        return tuple(name for name, definition in self.dictionary.items() if definition["group"] in groups)


def rolling(x, n, op="mean"):
    return getattr(pd.Series(x).rolling(n, min_periods=n), op)().to_numpy()


def lag(x, n=1):
    return np.r_[np.full(min(n, len(x)), np.nan), x[:-n]]


def divide(x, y):
    return np.divide(x, y, out=np.full(np.broadcast_shapes(np.shape(x), np.shape(y)), np.nan),
                     where=np.isfinite(y) & (y > 0))


def slope(x):
    weights = np.arange(-2., 3.) / 10.
    result = np.full(len(x), np.nan)
    if len(x) >= 5:
        result[4:] = np.convolve(x, weights[::-1], mode="valid")
    return result


def age_of_path(adjacent):
    i = np.arange(len(adjacent))
    return i - np.maximum.accumulate(np.where(adjacent, -1, i)) + 1


def rads_masked(close, adjacent, age):
    k, d = _rads(close, adjacent).T
    span = rolling(close, 21, "max") - rolling(close, 21, "min")
    span = np.where(age >= 21, span, np.nan)
    supported = rolling(span, 3, "sum") > 0
    return np.where(supported, k, np.nan), np.where(rolling(supported.astype(float), 4, "min") == 1, d, np.nan)


@njit
def local_dema(x, adjacent, length):
    result = np.empty(len(x), dtype=np.float64)
    alpha = 2. / (length + 1)
    first = second = np.nan
    for i, quote in enumerate(x):
        if adjacent[i]:
            first = alpha * quote + (1. - alpha) * first
            second = alpha * first + (1. - alpha) * second
        else:
            first = second = quote
        result[i] = 2. * first - second
    return result


def _frame(tape, width):
    bars = complete_bars(tape, width)
    if tape.domain.startswith("native_"):
        keep = ~overlaps_roll(bars.decision - width, bars.decision - 1)
        return type(bars)(*(getattr(bars, name)[keep] for name in bars.__slots__))
    return bars


def raw_blocks(bars, width, *, native=False, compact=False):
    adjacent = np.r_[False, np.diff(bars.decision) == width]
    age = age_of_path(adjacent)
    p, h, l = bars.close, bars.high, bars.low
    before = lag(p)
    tr = np.where(adjacent, np.maximum(h, before) - np.minimum(l, before), np.nan)
    unit = rolling(tr, 20)
    frameseg = [0, len(p)]
    if native:
        cut = np.flatnonzero(overlaps_roll(bars.decision[:-1], bars.decision[1:])) + 1
        frameseg = [0, *cut, len(p)]

    def by_segment(fn, *values):
        parts = [fn(*(values[lo:hi] for values in values)) for lo, hi in zip(frameseg[:-1], frameseg[1:])]
        if isinstance(parts[0], tuple):
            return tuple(np.concatenate(components) for components in zip(*parts))
        return np.concatenate(parts)

    m = local_dema(p, adjacent, 12) - local_dema(p, adjacent, 24)
    k, d = rads_masked(p, adjacent, age)
    ema174 = registered_ema174(p, adjacent)
    shop = {"macd": divide(m, unit), "macd_change": divide(np.where(adjacent, m - lag(m), np.nan), unit),
            "rads_level": (k - 50.) / 100., "rads_gap": (k - d) / 100.,
            "ema174_distance": divide(p - ema174, unit), "tr5_tr20": divide(rolling(tr, 5), unit)}
    if compact:
        return shop
    return adjacent, age, tr, unit, m, k, d, ema174, shop, by_segment


def core(fields, tape, bars, width, grid, unit, tr, adjacent, age):
    p = bars.close
    add = fields.put
    for n in (1, 3, 5, 12, 24):
        add(f"return_{n}_bps", np.where(age > n, 1e4 * np.log(p / lag(p, n)), np.nan),
            "price", "10,000 × log(close/lagged close)", f"{n} contiguous bars", "bp", signed=True)
    add("tr20_bps", divide(1e4 * unit, p), "price", "rolling mean of 20 true ranges / close × 10,000",
        "21 contiguous bars", "bp")
    add("tr5_tr20", divide(rolling(tr, 5), unit), "price", "mean(TR last 5) / mean(TR last 20)",
        "21 contiguous bars", "ratio")
    add("source_spread_bps", divide(1e4 * (bars.ask_close - p), p), "price",
        "completed source Ask close minus Bid close / Bid close × 10,000", "last minute", "bp",
        basis="paired source minute closes; trade-bar sources withhold cross-side spread")
    if tape.domain.startswith("native_"):
        fields.values["source_spread_bps"][:] = np.nan
    if tape.market in FX:
        cost = 1. + 1e4 * (bars.ask_close - p) / p
    else:
        spec = FuturesExecution(CONTRACTS[PROXY[tape.market][1]], SCENARIOS["base"])
        cost = 1e4 * spec.round_trip_usd / (p * spec.contract.point_value_usd)
    add("roundtrip_cost_est_bps", cost, "price", "contemporaneous frozen normal round-trip cost over Bid close",
        "current bar", "bp", basis="observed paired FX spread plus 1 bp fee or frozen micro futures RTC")
    add("close_from_open_tr20", divide(p - bars.open, unit), "price",
        "completed Bid body divided by TR20", "current and prior 20 bars", "TR20", signed=True)
    for n in (3, 12, 24):
        hi = np.where(age >= n, rolling(bars.high, n, "max"), np.nan)
        lo = np.where(age >= n, rolling(bars.low, n, "min"), np.nan)
        span = hi - lo
        add(f"range{n}_tr20", divide(span, unit), "price", "rolling high minus low divided by TR20",
            f"{n} contiguous bars plus TR20", "TR20")
        lower, upper = divide(p - lo, unit), divide(hi - p, unit)
        add(f"range{n}_adverse_edge", np.column_stack((lower, upper)), "price",
            "distance to rolling low for longs/high for shorts", f"{n} contiguous bars plus TR20", "TR20")
        add(f"range{n}_favorable_edge", np.column_stack((upper, lower)), "price",
            "distance to rolling high for longs/low for shorts", f"{n} contiguous bars plus TR20", "TR20")
    stamp = utc(bars.decision).tz_convert(NY)
    local = (stamp.hour * 60 + stamp.minute).to_numpy()
    add("ny_local_minute", local, "price", "New York local minute since midnight", "at decision", "minute",
        basis="America/New_York zoneinfo")
    flags = _session_flags(bars.decision, utc(bars.decision[0]), utc(bars.decision[-1]))
    for value, name in ((0, "other"), (1, "london_only"), (2, "new_york_only"), (3, "overlap")):
        add(f"session_{name}", flags == value, "price", "London and New York 08:00–17:00 local-window membership",
            "at decision", "flag", basis="local civil time with independent DST")
    add("contiguous_signal_bars", age, "price", "observed complete bars since latest wall-clock discontinuity",
        "as of decision", "bar", basis="UTC availability only")
    add("prior_clock_gap_minutes", np.r_[np.nan, np.diff(bars.decision) - width], "price",
        "elapsed minutes since previous complete bar less nominal bar length", "one predecessor", "minute",
        basis="UTC availability only")
    session_fields(fields, tape, bars, grid, unit)


def session_fields(fields, tape, bars, grid, unit):
    ids = session_at(grid, bars.decision)
    safe = np.maximum(ids, 0)
    valid = (ids >= 0) & grid.calendar_status.isin(["ordinary", "documented_early_close"]).to_numpy()[safe]
    valid &= ~grid.roll_guard.to_numpy()[safe]
    p = bars.close
    start = grid.open_minute.to_numpy()
    end = grid.close_minute.to_numpy()
    admitted_range = grid[["day_high", "day_low"]].copy()
    if "verified_h1_high" in grid:
        admitted_range["day_high"] = admitted_range.day_high.fillna(grid.verified_h1_high)
        admitted_range["day_low"] = admitted_range.day_low.fillna(grid.verified_h1_low)
    open_session = grid.calendar_status.ne("documented_closed")
    prior = admitted_range[open_session].shift()
    prior = prior.reindex(grid.index)
    previous_hi = prior.day_high.to_numpy()[safe]
    previous_lo = prior.day_low.to_numpy()[safe]
    adr = grid.adr14.to_numpy()[safe]
    exact_open = lookup(tape.clock, start)
    exact_final = lookup(tape.clock, end - 1)
    open_px = np.where(exact_open >= 0, tape.prices["bid_open"][np.maximum(exact_open, 0)], np.nan)
    final_px = np.where(exact_final >= 0, tape.prices["bid_close"][np.maximum(exact_final, 0)], np.nan)
    definite_calendar = grid.calendar_status.isin(["ordinary", "documented_early_close"]) & ~grid.roll_guard
    prev_close = pd.Series(np.where(definite_calendar, final_px, np.nan), index=grid.index)[open_session].shift().reindex(grid.index)
    sofar_hi, sofar_lo = np.full(len(p), np.nan), np.full(len(p), np.nan)
    bid_h, bid_l = tape.prices["bid_high"], tape.prices["bid_low"]
    left, right = np.searchsorted(bars.decision, start, side="right"), np.searchsorted(bars.decision, end, side="right")
    pause_lo, pause_hi = grid.pause_open.to_numpy(), grid.pause_close.to_numpy()
    for session, (a, b) in enumerate(zip(left, right)):
        if a == b or exact_open[session] < 0 or not valid[a]:
            continue
        source_lo, source_end = exact_open[session], bars.last[b - 1] + 1
        selected = bars.last[a:b] - source_lo
        observed = selected + 1
        expected = bars.decision[a:b] - start[session]
        if pause_lo[session] >= 0:
            expected -= np.clip(bars.decision[a:b] - pause_lo[session], 0, pause_hi[session] - pause_lo[session])
        supported = observed == expected
        sofar_hi[a:b] = np.where(supported, np.maximum.accumulate(bid_h[source_lo:source_end])[selected], np.nan)
        sofar_lo[a:b] = np.where(supported, np.minimum.accumulate(bid_l[source_lo:source_end])[selected], np.nan)
    group = "day_range"
    args = {"basis": "declared analysis calendar with exact completed Bid", "known": "session open or current close"}
    fields.put("minutes_since_open", np.where(valid, bars.decision - start[safe], np.nan), group,
               "decision UTC minute minus known scheduled open", "current session", "minute", **args)
    fields.put("minutes_until_close", np.where(valid, end[safe] - bars.decision, np.nan), group,
               "known scheduled end minus decision UTC minute", "current session", "minute", **args)
    fields.put("range_sofar_bps", divide(1e4 * (sofar_hi - sofar_lo), p), group,
               "witnessed session high minus low through T over current price", "complete scheduled prefix", "bp", **args)
    fields.put("range_sofar_adr", divide(sofar_hi - sofar_lo, adr), group, "range so far / prior-session ADR14",
               "complete prefix and 14 completed supported prior sessions", "ADR", **args)
    fields.put("move_from_session_open", np.where(valid, divide(p - open_px[safe], unit), np.nan), group,
               "current close minus exact start-slot open / TR20", "current session", "TR20", signed=True, **args)
    fields.put("opening_gap", np.where(valid, divide(open_px[safe] - prev_close.to_numpy()[safe], unit), np.nan),
               group, "opening Bid minus preceding supported session close / TR20", "previous session", "TR20",
               signed=True, **args)
    q = np.where(valid, divide(p - previous_lo, previous_hi - previous_lo), np.nan)
    q = np.column_stack((q, 1. - q))
    fields.put("prior_session_position_unclipped", q, group, "(close−prior low)/(prior high−prior low); short 1−q",
               "previous completed supported session", "ratio", **args)
    r = sofar_hi - sofar_lo
    # The registered period-band definition has distinct regimes for observed
    # ranges smaller than, equal to, or larger than the prior average range.
    lo = np.where(r < adr, sofar_hi - adr, np.where((r <= adr) | (p >= open_px[safe]), sofar_lo, sofar_hi - adr))
    hi = np.where(r < adr, sofar_lo + adr, np.where((r <= adr) | (p < open_px[safe]), sofar_hi, sofar_lo + adr))
    position = divide(p - lo, hi - lo)
    fields.put("registered_daily_range_position", np.column_stack((position, 1. - position)), group,
               "registered unclipped causal daily range position using the three ADR14 edge cases",
               "14 prior complete sessions and current complete prefix", "ratio", **args)
    for kind, freq in (("weekly", "W-FRI"), ("monthly", "M")):
        period = pd.to_datetime(grid.session).dt.to_period(freq)
        admitted = admitted_range[open_session]
        age_period = period[open_session]
        previous = admitted.groupby(age_period).cummax()["day_high"].groupby(age_period).shift()
        lower = admitted.groupby(age_period).cummin()["day_low"].groupby(age_period).shift()
        incomplete = admitted.day_high.isna().groupby(age_period).cummax().groupby(age_period).shift(fill_value=False)
        ranges = admitted.groupby(age_period).agg(high=("day_high", "max"), low=("day_low", "min"),
                                                  days=("day_high", "size"), finite=("day_high", "count"))
        period_range = (ranges.high - ranges.low).where(ranges.days == ranges.finite)
        scale = period_range.shift().rolling(14, min_periods=14).mean()
        starts = pd.Series(open_px, index=grid.index)[open_session].groupby(age_period).nth(0)
        open_by_period = dict(zip(age_period.reindex(starts.index), starts))
        px = period.map(open_by_period).to_numpy()[safe]
        known = ~incomplete.reindex(grid.index, fill_value=True).to_numpy()[safe]
        high = np.fmax(sofar_hi, previous.reindex(grid.index).to_numpy()[safe])
        low = np.fmin(sofar_lo, lower.reindex(grid.index).to_numpy()[safe])
        typical = period.map(scale).to_numpy()[safe]
        r = high - low
        lower_edge = np.where(r < typical, high - typical,
                              np.where((r <= typical) | (p >= px), low, high - typical))
        upper_edge = np.where(r < typical, low + typical,
                              np.where((r <= typical) | (p < px), high, low + typical))
        q = divide(p - lower_edge, upper_edge - lower_edge)
        supported = valid & known & np.isfinite(sofar_hi) & np.isfinite(px)
        if tape.market not in FX and not tape.domain.startswith("native_"):
            supported[:] = False
        q = np.where(supported, q, np.nan)
        fields.put(f"registered_{kind}_range_position", np.column_stack((q, 1. - q)), group,
                   "registered unclipped period range position using the three mean-range edge cases",
                   f"14 previous fully supported {kind} periods and full current prefix", "ratio", **args)
    gaps = (open_px - prev_close.to_numpy()) ** 2
    inside = (final_px - open_px) ** 2
    if tape.market not in FX and not tape.domain.startswith("native_"):
        gaps[:] = np.nan
    confirm = grid.calendar_status.isin(["ordinary", "documented_early_close"]).to_numpy()
    gaps[~confirm] = np.nan
    inside[~confirm] = np.nan
    energy = divide(lag(rolling(gaps, 20, "sum")), lag(rolling(gaps + inside, 20, "sum")))
    fields.put("opening_gap_energy_20", np.where(valid, energy[safe], np.nan), "stochastic",
               "sum squared session gaps divided by sum squared gaps and intraday moves",
               "20 completed endpoints and preceding close", "ratio", **args)
    if tape.market in FX:
        steps = (.001, .0025, .005, .01, .05)
        tick = .00001
    else:
        steps = (5., 10., 25., 50., 100.)
        tick = .25 if tape.domain.startswith("native_") else .001
    price_units = np.rint(p / tick).astype(np.int64)
    for name, step in zip(("fine", "second", "coarse_1", "coarse_2", "coarse_3"), steps):
        ticks = round(step / tick)
        below = np.where(price_units >= ticks, (price_units % ticks) * tick, np.nan)
        above = (-price_units % ticks) * tick
        for suffix, x in (("adverse", np.column_stack((below, above))),
                          ("favorable", np.column_stack((above, below)))):
            fields.put(f"round_{name}_{suffix}", divide(x, adr[:, None]), "round",
                       f"distance to nearest {suffix} grid at spacing {step:g}, in ADR14; touch gives zero",
                       "current nominal Bid and frozen ADR14", "ADR", **args)
            fields.put(f"round_{name}_{suffix}_bps", divide(1e4 * x, p[:, None]), "round",
                       f"distance to nearest {suffix} grid at spacing {step:g} / close × 10,000",
                       "current nominal Bid", "bp", **args)


@njit
def anchor_geometry(high, low, close, points, adjacent, macd, tr20, tick):
    """Latest and competing seven-bar P/A/B structures, each known at i."""
    result = np.full((len(close), 2, 29), np.nan, dtype=np.float32)
    for direction in range(2):
        sign = 1 if direction == 0 else -1
        adverse, favorable = (low, high) if sign == 1 else (high, low)
        p = a = b = c = prior_a = prior_b = prior_p = -1
        last_inward = last_outward = -1
        zone_released = -1
        total = np.zeros(len(close))
        for i in range(len(close)):
            if not adjacent[i]:
                p = a = b = c = prior_a = prior_b = prior_p = -1
                last_inward = last_outward = -1
                zone_released = -1
                total[i] = 0.
                segment = i
            else:
                total[i] = total[i - 1] + abs(close[i] - close[i - 1])
            j = i - 3
            if j >= segment:
                if points[j] == sign:
                    last_inward = j
                elif points[j] == -sign:
                    if last_outward >= 0 and last_inward > last_outward:
                        prior_p, prior_a, prior_b = p, a, b
                        p, a, b, c = last_outward, last_inward, j, j + 1
                        zone_released = -1
                        for k in range(j + 2, i + 1):
                            if sign * adverse[k] <= sign * adverse[c]:
                                c = k
                    last_outward = j
            if b < 0 or i <= b or not np.isfinite(tr20[i]):
                continue
            if sign * adverse[i] <= sign * adverse[c]:
                c = i
            span = sign * (favorable[b] - adverse[a])
            drive = sign * (favorable[p] - adverse[a])
            if min(span, drive) <= 0:
                continue
            depth = sign * (favorable[b] - adverse[c]) / span
            result[i, direction, 0] = depth
            result[i, direction, 1] = sign * (favorable[b] - close[i]) / span
            result[i, direction, 2] = i - c
            result[i, direction, 3] = i - b
            if np.isfinite(tr20[max(0, p - 1)]) and p > segment:
                result[i, direction, 4] = drive / tr20[p - 1]
                result[i, direction, 5] = span / tr20[p - 1]
            drive_travel, reaction_travel = total[a] - total[p], total[b] - total[a]
            result[i, direction, 6] = sign * (close[p] - close[a]) / drive_travel if drive_travel else 0.
            result[i, direction, 7] = sign * (close[b] - close[a]) / reaction_travel if reaction_travel else 0.
            result[i, direction, 8] = (span / (b - a)) / tr20[i]
            result[i, direction, 9] = depth * span / max(1, c - b) / tr20[i]
            retest_macd = sign * (macd[c] - macd[a]) / tr20[i]
            result[i, direction, 10] = sign * (adverse[c] - adverse[a]) / span
            result[i, direction, 11] = retest_macd
            result[i, direction, 12] = sign * (macd[i] - macd[c]) / tr20[i]
            result[i, direction, 13] = sign * (close[i] - adverse[c]) / tr20[i]
            if prior_b >= 0:
                prior_span = sign * (favorable[prior_b] - adverse[prior_a])
                if prior_span > 0:
                    result[i, direction, 14] = span / prior_span
                    result[i, direction, 15] = sign * (adverse[a] - adverse[prior_a]) / tr20[i]
            for ordinal, ratio in enumerate((.382, .5, .618, .786, 1.618, 2.618, 3.14, 4.236)):
                level = np.floor((adverse[a] + sign * span * ratio) / tick + .5) * tick
                if level > 0.:
                    result[i, direction, 16 + ordinal] = sign * (level - close[i]) / tr20[i]
            level = np.floor((adverse[a] + sign * span * 6.85) / tick + .5) * tick
            if level > 0.:
                result[i, direction, 24] = sign * (level - close[i]) / tr20[i]
            if zone_released < 0 and depth >= .61:
                zone_released = i
            if zone_released >= 0 and i - zone_released >= 19:
                partial = favorable[b] - sign * .61 * span
                hits = 0
                for z in range(i - 19, i + 1):
                    hits += min(adverse[a], partial) <= close[z] <= max(adverse[a], partial)
                result[i, direction, 25] = hits
            price_delta = result[i, direction, 10]
            result[i, direction, 26] = 1. if price_delta <= 0. and retest_macd > 0. else 0.
            result[i, direction, 27] = 1. if price_delta > 0. and retest_macd < 0. else 0.
            if i > c:
                post_c_travel = total[i] - total[c]
                result[i, direction, 28] = sign * (close[i] - close[c]) / post_c_travel if post_c_travel else 0.
    return result


ANCHOR_FIELDS = (
    ("retest_depth", "signed B-to-retest-extreme distance / positive A-to-B span", "ratio"),
    ("decision_depth", "signed B-to-current-close distance / positive A-to-B span", "ratio"),
    ("age_from_retest_extreme", "completed bars since C", "bar"),
    ("age_from_reaction", "completed bars since B", "bar"),
    ("drive_size", "P-to-A excursion / TR20 before P", "TR20"),
    ("reaction_size", "A-to-B excursion / TR20 before P", "TR20"),
    ("drive_efficiency", "signed adverse displacement across P→A / close travel", "ratio"),
    ("reaction_efficiency", "signed favorable displacement across A→B / close travel", "ratio"),
    ("reaction_speed", "A-to-B excursion per bar / current TR20", "TR20 per bar"),
    ("correction_speed", "B-to-C excursion per bar / current TR20", "TR20 per bar"),
    ("retest_price_delta", "signed C-minus-A wick difference / A-to-B span", "ratio"),
    ("retest_macd_delta", "signed MACD change from A to C / TR20", "TR20"),
    ("macd_response", "signed MACD change from C to T / TR20", "TR20"),
    ("price_response", "signed price change from C to T / TR20", "TR20"),
    ("competing_anchor_span_ratio", "latest positive A-B span over previous positive A-B span", "ratio"),
    ("competing_anchor_adverse_shift", "signed latest minus previous A / TR20", "TR20"),
    *((f"fib_distance_{name}", f"signed tick-rounded level at {ratio:g} of A→B measured from A, minus close / TR20", "TR20")
      for name, ratio in zip(("0382", "050", "0618", "0786", "1618", "2618", "314", "4236", "685"),
                             (.382, .5, .618, .786, 1.618, 2.618, 3.14, 4.236, 6.85))),
    ("retest_zone_closes_20", "20 closes in 61–100% visible A/B zone after first observed depth of at least 61%", "count"),
    ("regular_macd_divergence", "retest price at or beyond A and relative signed MACD improved", "flag"),
    ("hidden_macd_divergence", "retest price inside A and relative signed MACD weakened", "flag"),
    ("post_c_path_efficiency", "signed close displacement since C divided by witnessed close travel", "ratio"),
)


def full_features(tape, bars, width, grid, *, context_cache=None, native=False, compact_only=False):
    p, h, l = bars.close, bars.high, bars.low
    fields = Fields(len(p))
    adjacent, age, tr, unit, m, k, d, ema174, shop, segment = raw_blocks(bars, width, native=native)
    core(fields, tape, bars, width, grid, unit, tr, adjacent, age)
    add = fields.put
    group = "shopster_momentum"
    for name, formula, lookback in (
            ("macd", "first-value-seeded DEMA12−DEMA24 divided by TR20", "contiguous segment plus strict 21 bars"),
            ("macd_change", "difference in DEMA12−DEMA24 divided by TR20", "adjacent pair plus TR20"),
            ("rads_level", "(native masked K−50)/100", "23 contiguous bars with positive input ranges"),
            ("rads_gap", "(native masked K−D)/100", "26 contiguous bars with positive input ranges"),
            ("ema174_distance", "(close minus first-value-seeded EMA174) / TR20", "174 contiguous bars")):
        add(name, shop[name], group, formula, lookback, "ratio", signed=True)
    if compact_only:
        return fields
    signal = local_dema(m, adjacent, 9)
    for name, x, formula in (("macd_signal", signal, "DEMA9 of the native Shopster MACD"),
                             ("macd_gap", m - signal, "native Shopster MACD minus its DEMA9"),
                             ("macd_slope", slope(m), "five-bar OLS slope of Shopster MACD"),
                             ("macd_curvature", slope(m) - lag(slope(m)), "one-bar change in five-bar MACD slope")):
        add(name, divide(x, unit), group, f"{formula} / TR20", "causal observed sequence plus strict TR20", "TR20", signed=True)
    add("rads_slope", (k - lag(k)) / 100., group, "one-bar change of native masked K / 100",
        "contiguous native RADS inputs", "ratio", signed=True)
    gap = k - d
    prev_gap = lag(gap)
    cross = np.where((gap > 0) & (prev_gap <= 0), 1., np.where((gap < 0) & (prev_gap >= 0), -1., 0.))
    add("rads_cross", np.where(np.isfinite(gap + prev_gap) & adjacent, cross, np.nan), group,
        "crossing direction of native K−D", "two contiguous supported RADS states", "signed flag", signed=True)
    for n in (89, 174, 729):
        v = segment(lambda x: curves.smooth(x, 2. / (n + 1), 1), p)
        add(f"ema{n}_slope", np.where(age >= n + 4, divide(slope(v), unit), np.nan), group,
            f"OLS5 of first-value-seeded EMA{n} / TR20", f"{n}+4 contiguous bars", "TR20 per bar", signed=True)
        if n != 174:
            add(f"ema{n}_distance", np.where(age >= n, divide(p - v, unit), np.nan), group,
                f"Bid close minus first-value-seeded EMA{n} / TR20", f"{n} contiguous bars", "TR20", signed=True)
    path = math.paths(p, adjacent)
    for i, (name, formula, lookback) in enumerate(zip(math.PATH_NAMES, (
            "sample SD of log returns", "variance of 59 five-bar overlapping sums / five times variance of 63 one-bar log returns",
            "square of sum of squared returns divided by sum of fourth powers",
            "registered 20-return local variance location using previous 20 returns to scale kernel weights",
            "log(SD(last 10 returns)/SD(last 63 returns))", "absolute close displacement / absolute close travel"),
            (20, 63, 20, 40, 63, 20))):
        add(name, path[:, i], "stochastic", formula, f"{lookback} contiguous completed log returns", "ratio")
    sigma = path[:, 0] * np.sqrt(20.)
    # Mirror only moneyness. The volatility correction is unsigned.
    d2 = divide(np.log(p / ema174), sigma)
    add("d2_ema174_local", d2[:, None] * SIGNED - .5 * sigma[:, None], "stochastic",
        "signed log(close/registered EMA174)/(sd20·sqrt(20)) minus half of sd20·sqrt(20)",
        "174 contiguous bars and positive 20-return log SD", "ratio")
    point = pivots(SimpleNamespace(starts=bars.decision - width, frame=width, high=h, low=l,
                                  block=np.cumsum(~adjacent)))
    tick = .00001 if tape.market in FX else (.25 if native else .001)
    anchors = anchor_geometry(h, l, p, point, adjacent, m, unit, tick)
    for i, (name, definition, units) in enumerate(ANCHOR_FIELDS):
        add(name, anchors[:, :, i], "shopster_geometry", definition,
            "latest adjacent confirmed 7-bar P/A/B; C through T; previous structure where needed", units,
            support="confirmation at third right-hand completed bar; invalid or absent geometry is unavailable")

    fast = segment(lambda x, hi, lo: _indicators(x, hi, lo, "macd_line", True), p, h, l)
    z, delta, adx, tema, sma, regime, macd, macd_ma, hma161, hma_slope = fast
    group = "fast_trend"
    for name, x, definition in (
            ("fast_zlag_main_bps", z, "first-value-seeded DEMA12 minus DEMA24"),
            ("fast_zlag_signal_bps", segment(lambda x: _dema(x, 9), z), "DEMA9 of ZeroLag main"),
            ("fast_macd61_89_bps", macd, "SMA-seeded EMA61 minus EMA89"),
            ("fast_macd_line_sma89_bps", macd_ma, "SMA89 of the EMA61−EMA89 line"),
            ("fast_macd_margin_bps", delta, "EMA61−EMA89 line minus its SMA89"),
            ("fast_hma161_slope_bps", hma_slope, "HMA161 one-completed-bar change"),
            ("fast_sma9_distance_bps", p - sma, "Bid close minus SMA9")):
        add(name, divide(1e4 * x, p), group, f"{definition}, divided by Bid close × 10,000",
            "pinned observed-complete calculation, native roll reset", "bp", signed=True)
    why = segment(_starts, regime, p - sma)
    valid = np.isfinite(z + delta + adx + tema + sma + hma_slope)
    add("fast_regime", np.where(valid, regime, np.nan), group, "pinned signed Fast Trend agreement", "full curve warm-up",
        "sign", signed=True, support="observed-complete sequence; elapsed gaps are exposed separately")
    add("fast_reclaim", np.where(valid & adjacent, np.where(why == 2, regime, 0), np.nan), group,
        "pinned SMA9 reclaim event with adjacent predecessor", "aligned state since latest regime transition", "sign",
        signed=True)
    add("fast_adx14", adx, group, "pinned Wilder ADX14 in complete-observation sequence",
        "28 or more completed bars; native roll reset", "ADX unit")
    add("fast_adx_minus_tema", adx - tema, group, "ADX14 minus its three-stage SMA-seeded TEMA789",
        "2,392 or more completed bars; native roll reset", "ADX unit")
    strict_adx = math.adx_columns(h, l, p, adjacent)
    position = strict_adx["adx_tema789_position"]
    add("strict_adx_band_position", position, group, "(ADX14−TEMA789)/population SD(raw ADX last 789)",
        "2,392 contiguous bars and nonzero SD", "SD")
    for n, multiplier in enumerate(ADX_BAND_MULTIPLIERS):
        add(f"strict_adx_band_distance_{n}", position - multiplier, group,
            f"strict ADX band position minus local multiplier {multiplier}", "2,392 contiguous bars", "SD")

    _, roster, _ = source_reference()
    hma_periods = sorted({a for family, _, a, _ in roster if family == "HMA"})
    tema_periods = sorted({b for family, _, _, b in roster if family == "HMA"})
    group = "hma"
    for n in hma_periods:
        base = segment(lambda x: curves.hma(x, n), p)
        first = base - lag(base)
        for suffix, x, formula in (("distance", p - base, "close minus HMA"),
                                   ("slope", first, "one-bar change in HMA"),
                                   ("curvature", first - lag(first), "one-bar change in HMA slope")):
            add(f"hma{n}_{suffix}", divide(1e4 * x, p), group, f"{formula}{n} / close × 10,000",
                "pinned complete-observation HMA; native roll reset", "bp", signed=True)
    stable_tr = np.maximum(h, np.r_[p[0], p[:-1]]) - np.minimum(l, np.r_[p[0], p[:-1]])
    for n in tema_periods:
        tema, atr = segment(lambda x, y: curves.fib_basis(x, y, n), p, stable_tr)
        distance = divide(p - tema, atr)
        add(f"tema{n}_atr_distance", distance, group, f"(close−TEMA{n})/native smoothed TR{n}",
            "pinned sleeve bases, completed observations; native roll reset", "sleeve ATR", signed=True)
        add(f"tema{n}_slope_bps", divide(1e4 * (tema - lag(tema)), p), group,
            f"one-bar TEMA{n} change / close × 10,000", "pinned sleeve bases", "bp", signed=True)
    hist, float_line = segment(lambda x: curves.floating_macd(curves.ema(x, 61), curves.ema(x, 89)), p)
    for name, x, definition in (("hma_histogram", hist, "61/89/37 MACD histogram"),
                                 ("hma_histogram_sma89", float_line, "SMA89 of the 61/89/37 histogram"),
                                 ("hma_floating_margin", hist - float_line, "61/89/37 histogram minus its SMA89")):
        add(name, divide(1e4 * x, p), group, f"{definition} / close × 10,000",
            "pinned complete-observation series; native roll reset", "bp", signed=True)
    if context_cache is not None:
        contextual(fields, tape, bars, width, context_cache, native=native)
    return fields


def contextual(fields, tape, bars, width, cache, *, native):
    for other in CONTEXT_WIDTHS:
        if other == width:
            continue
        if other not in cache:
            context_bars = _frame(tape, other)
            cache[other] = (context_bars.decision, raw_blocks(context_bars, other, native=native, compact=True))
        decision, features = cache[other]
        index = np.searchsorted(decision, bars.decision, side="right") - 1
        i = np.maximum(index, 0)
        age = np.where(index >= 0, bars.decision - decision[i], np.nan)
        available = np.isfinite(age) & (age < other)
        fields.put(f"ctx{other}m_age", age, "context", f"minutes since latest complete {other}m close",
                   "last completed bar, never forward", "minute", basis="UTC source clock")
        for name, x in features.items():
            fields.put(f"ctx{other}m_{name}", np.where(available, x[i], np.nan), "context",
                       f"registered {name} at the latest available {other}m close",
                       f"same {other}m history as its own anchor specification", "ratio", signed=name != "tr5_tr20",
                       support="last completed source bar at or before T and younger than its cadence",
                       known="selected complete source close at or before decision")


def bars_and_features(tape, width, grid, *, full=True, context_cache=None):
    bars = _frame(tape, width)
    return bars, full_features(tape, bars, width, grid, context_cache=context_cache,
                              native=tape.domain.startswith("native_"), compact_only=not full)
