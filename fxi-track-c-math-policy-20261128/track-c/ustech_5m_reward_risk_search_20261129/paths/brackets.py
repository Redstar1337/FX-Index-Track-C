"""USTech brackets in side-oriented modeled liquidation coordinates."""

from itertools import product

import numpy as np
from numba import njit


TARGETS = (.05, .10, .15, .20, .25, .30, .40)
STOPS = (.05, .10, .20, "struct")
HORIZONS = (30, 60)
GRID = tuple(product(TARGETS, STOPS, HORIZONS))
FRAME, INCREMENT, PAD, FEE, STRESS_PAD = 5, .25, .375, .305, .125

UNAVAILABLE, CANCELLED, ENTRY_UNKNOWN, EXIT_UNKNOWN, PRICED = range(5)
STATUS_NAMES = ("unavailable", "cancelled", "entry_unknown", "exit_unknown", "priced")

(
    INELIGIBLE, BAD_ADR, INCOMPLETE_BAR, OUTSIDE_CLOCK,
    LATENCY_CERTAIN, LATENCY_POSSIBLE, PREFILL_OPEN,
    MISSING_LATENCY, MISSING_ENTRY, MISSING_LATENCY_AND_ENTRY,
    MISSING_MONITOR, MISSING_EXIT, AT_OPEN, NEXT_OPEN, AT_EXPIRY,
) = range(15)
REASON_NAMES = (
    "ineligible", "unavailable_adr", "incomplete_decision_bar", "outside_entry_clock",
    "prefill_latency_guaranteed", "prefill_latency_possible", "prefill_open",
    "missing_prefill_latency", "missing_entry_open", "missing_latency_and_entry_open",
    "missing_monitored_minute", "missing_next_open", "opening_barrier", "next_open", "expiry_open",
)

TARGET, STOP, EXPIRY = 1, 2, 4
UNKNOWN_ORDER = TARGET | STOP | EXPIRY

OPEN, CLOSE, POSSIBLE_LOW, KNOWN_LOW, KNOWN_HIGH, POSSIBLE_HIGH, FILL = range(7)

INT_FIELDS = (
    "status", "reason", "entry_t", "expiry_t", "release_t", "event_t", "trigger_mask",
    "event_mask", "event_gap_t", "settlement_gap_t",
)
REAL_FIELDS = (
    "entry_price", "exit_price", "target_price", "stop_price", "risk_points", "reward_risk",
    "gross_bps", "sided_bps", "net_bps", "stress_bps", "stop_gap_bps", "target_gap_bps",
    "target_first_lo", "target_first_hi",
)


def geometry_inputs(ids):
    return np.array([(target, -1. if stop == "struct" else stop, expiry)
                     for target, stop, expiry in (GRID[i] for i in ids)], dtype=np.float64)


@njit
def first_order(x, entry, end, target, stop):
    """Bound first passage using observed opens and marginal OHLC envelopes."""
    possible = 0
    for minute in range(entry, end + 1):
        opening = x[minute, OPEN]
        if not np.isfinite(opening):
            return possible | UNKNOWN_ORDER, minute
        if opening >= target:
            return possible | TARGET, -1
        if opening <= stop:
            return possible | STOP, -1
        if minute == end:
            return possible | EXPIRY, -1
        if x[minute, POSSIBLE_HIGH] >= target:
            possible |= TARGET
        if x[minute, POSSIBLE_LOW] <= stop:
            possible |= STOP
        if x[minute, KNOWN_HIGH] >= target or x[minute, KNOWN_LOW] <= stop:
            return possible, -1
    raise ValueError("Empty path")


@njit
def market_exit(x, entry, end, target, stop):
    """Return the monitored economic route at observable liquidation openings."""
    for minute in range(entry, end + 1):
        opening = x[minute, OPEN]
        if not np.isfinite(opening):
            return np.nan, -1, minute, 0, MISSING_MONITOR, minute
        if opening >= target:
            return opening, minute, minute, TARGET, AT_OPEN, -1
        if opening <= stop:
            return opening, minute, minute, STOP, AT_OPEN, -1
        if minute == end:
            return opening, minute, minute, EXPIRY, AT_EXPIRY, -1
        trigger = 0
        if x[minute, POSSIBLE_HIGH] >= target:
            trigger |= TARGET
        if x[minute, POSSIBLE_LOW] <= stop:
            trigger |= STOP
        if trigger:
            mark = x[minute + 1, OPEN]
            if np.isfinite(mark):
                return mark, minute + 1, minute, trigger, NEXT_OPEN, -1
            return np.nan, -1, minute, trigger, MISSING_EXIT, minute + 1
    raise ValueError("Empty path")


@njit
def clear_decision(x, t):
    return np.isfinite(x[t - FRAME:t]).all()


@njit
def one(x, side, t, adr, target_fraction, stop_fraction, expiry, eligible, integers, reals):
    flat = len(x) - 1
    start = t + 1
    end = min(t + expiry, flat)
    integers[:] = (UNAVAILABLE, INELIGIBLE, -1, -1, -1, -1, 0, 0, -1, -1)
    reals[:] = np.nan
    if not eligible:
        return
    if not np.isfinite(adr) or adr <= 0:
        integers[1] = BAD_ADR
        return
    if t < FRAME or start >= flat:
        integers[1] = OUTSIDE_CLOCK
        return
    if not clear_decision(x, t):
        integers[1] = INCOMPLETE_BAR
        return

    integers[2] = start
    integers[3] = end
    integers[4] = flat
    open_known = np.isfinite(x[start, OPEN]) and np.isfinite(x[start, FILL])
    latency_known = np.isfinite(x[t, OPEN])
    structural = stop_fraction < 0.
    stop = np.nan
    if structural:
        stop = np.min(x[t - FRAME:t, POSSIBLE_LOW]) - INCREMENT
        reals[3] = side * stop
        breach = latency_known and x[t, POSSIBLE_LOW] <= stop
        if breach or (open_known and x[start, OPEN] <= stop):
            integers[0] = CANCELLED
            integers[4] = start
            integers[5] = t if breach else start
            if breach:
                integers[1] = LATENCY_CERTAIN if x[t, KNOWN_LOW] <= stop else LATENCY_POSSIBLE
            else:
                integers[1] = PREFILL_OPEN
            reals[6:10] = 0.
            reals[12:14] = 0.
            return

    if not open_known or (structural and not latency_known):
        integers[0] = ENTRY_UNKNOWN
        missing_latency = structural and not latency_known
        if missing_latency and not open_known:
            integers[1] = MISSING_LATENCY_AND_ENTRY
        else:
            integers[1] = MISSING_LATENCY if missing_latency else MISSING_ENTRY
        gap = t if missing_latency else start
        integers[7:10] = (UNKNOWN_ORDER, gap, gap)
        reals[12:14] = (0., 1.)
        return

    entered = x[start, FILL]
    width = target_fraction * adr
    target = entered + width
    if not structural:
        stop = entered - stop_fraction * adr
    risk = entered - stop
    reals[:6] = (side * entered, np.nan, side * target, side * stop, risk, width / risk)

    event_mask, event_gap = first_order(x, start, end, target, stop)
    exit_at, release, event, trigger, reason, settlement_gap = market_exit(x, start, end, target, stop)
    integers[1] = reason
    integers[5:10] = (event, trigger, event_mask, event_gap, settlement_gap)
    reals[12] = event_mask == TARGET
    reals[13] = (event_mask & TARGET) != 0
    if not np.isfinite(exit_at):
        integers[0] = EXIT_UNKNOWN
        return

    integers[0] = PRICED
    integers[4] = release
    reals[1] = side * exit_at
    move = exit_at - entered
    normal_scale = 1e4 / (side * entered)
    reals[6:10] = (
        (move + 2 * PAD) * normal_scale,
        move * normal_scale,
        (move - 2 * FEE) * normal_scale,
        1e4 * (move - 2 * (FEE + STRESS_PAD)) / (side * (entered + STRESS_PAD)),
    )
    if trigger & STOP:
        reals[10] = max(0., (stop - exit_at) * normal_scale)
    if trigger & TARGET:
        reals[11] = (exit_at - target) * normal_scale


@njit
def day_brackets(ex, offsets, eligible, adr, geometry):
    """Rows are clock-major, then short/long, then configuration."""
    n = len(offsets) * 2 * len(geometry)
    integers = np.empty((n, len(INT_FIELDS)), dtype=np.int32)
    reals = np.empty((n, len(REAL_FIELDS)), dtype=np.float64)
    row = 0
    for i in range(len(offsets)):
        for side in (-1, 1):
            x = ex[0 if side == 1 else 1]
            for j in range(len(geometry)):
                target, stop, expiry = geometry[j]
                one(x, side, offsets[i], adr, target, stop, int(expiry), eligible[i], integers[row], reals[row])
                row += 1
    return integers, reals
