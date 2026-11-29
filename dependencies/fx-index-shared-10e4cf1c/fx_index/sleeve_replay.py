"""Numerical curves and minute order replay for the local FIB61 sleeve port."""

from __future__ import annotations

from enum import IntEnum
from math import isqrt
from typing import NamedTuple

import numpy as np
from numba import njit


@njit
def smooth(values, alpha, seed_length):
    """Smooth a finite suffix, with an SMA seed or a first-value seed."""
    result = np.full(len(values), np.nan)
    first = 0
    while first < len(values) and np.isnan(values[first]):
        first += 1
    seed = first + seed_length - 1
    if seed < len(values):
        result[seed] = values[first:seed + 1].sum() / seed_length
        for index in range(seed + 1, len(values)):
            result[index] = alpha * values[index] + (1.0 - alpha) * result[index - 1]
    return result


def ema(values, length):
    return smooth(values, 2.0 / (length + 1), length)


def _average(values, weights):
    result = np.full(len(values), np.nan)
    if len(values) >= len(weights):
        result[len(weights) - 1:] = np.convolve(values, weights[::-1], mode="valid") / weights.sum()
    return result


def hma(values, length):
    def weights(size):
        return np.arange(1, size + 1, dtype=np.float64)

    inner = 2 * _average(values, weights(length // 2)) - _average(values, weights(length))
    return _average(inner, weights(isqrt(length)))


def fib_basis(close, true_range, length):
    first = ema(close, length)
    second = ema(first, length)
    tema = 3 * first - 3 * second + ema(second, length)
    atr = smooth(true_range, 1.0 / length, 1)
    return tema, atr


def fib_bands(tema, atr, side):
    return tema - side * 1.618 * atr, tema - side * 4.23 * atr


def floating_macd(fast, slow):
    main = fast - slow
    hist = main - ema(main, 37)
    return hist, _average(hist, np.ones(89))


def cross_signals(fast, slow, close, adjacent, side=1):
    separation = side * (fast - slow)
    previous = np.r_[np.nan, separation[:-1]]
    enter = adjacent & (separation > 0) & (previous <= 0)
    leave = adjacent & (side * (close - slow) < 0) & np.isfinite(fast)
    return enter, leave


def hma_signals(trend, hist, floating, limit, guard, adjacent, side=1):
    previous = np.r_[np.nan, trend[:-1]]
    enter = adjacent & (side * (trend - previous) > 0) & (side * (hist - floating) > 0) & (guard > 0) & (limit > 0)
    ratio = np.divide(trend, previous, out=np.full(len(trend), np.nan), where=previous != 0)
    leave = adjacent & (side * (ratio - 1) < -0.0001)
    return enter, leave


class Status(IntEnum):
    UNAVAILABLE_OPEN = 0
    OPEN_BELOW_GUARD = 1
    LIMIT_EXPIRED = 2
    LIMIT_POSSIBLE_ONLY = 3
    LIMIT_CENSORED = 4
    POSITION_CENSORED = 5
    CLOSED = 6
    OPEN_ABOVE_GUARD = 7


class EntryKind(IntEnum):
    NONE = 0
    MARKET = 1
    LIMIT_OPEN = 2
    LIMIT_TOUCH = 3


class QuoteSides(NamedTuple):
    """Paired minute arrays in buy, sell order."""

    opening: tuple[np.ndarray, np.ndarray]
    possible_touch: tuple[np.ndarray, np.ndarray]
    assured_touch: tuple[np.ndarray, np.ndarray]
    market: tuple[np.ndarray, np.ndarray]
    spread: np.ndarray


EVENT_DTYPE = np.dtype([
    ("decision", "i8"), ("working_start", "i8"), ("working_expiry", "i8"), ("known_at", "i8"),
    ("entry_minute", "i8"), ("exit_decision", "i8"), ("exit_minute", "i8"),
    ("side", "i1"), ("status", "u1"), ("entry_kind", "u1"), ("possible_touch", "?"),
    ("limit", "f8"), ("guard", "f8"), ("entry", "f8"), ("exit", "f8"),
    ("entry_spread", "f8"), ("exit_spread", "f8"),
    ("availability_state", "u1"), ("availability_evidence_index", "i4"),
])

GAP_DTYPE = np.dtype([
    ("order_decision", "i8"), ("side", "i1"), ("status_at_uncertainty", "u1"),
    ("uncertainty_reference", "i8"), ("exit_intent", "i8"), ("exit_intent_at_uncertainty", "i8"),
    ("resume_opening", "i8"), ("flat_available", "i8"), ("next_entry_at", "i8"),
    ("entry_order_start", "i8"), ("entry_order_expiry", "i8"),
    ("calendar_state", "u1"), ("availability_evidence_index", "i4"),
    ("modeled_close_quote", "f8"),
])


@njit
def _limit_order(minutes, opening, possible_touch, assured_touch, windows, required_windows,
                 first, boundary, working_minutes, limit, guard, side=1):
    start = minutes[first]
    if side * opening[first] < side * guard:
        status = Status.OPEN_BELOW_GUARD if side == 1 else Status.OPEN_ABOVE_GUARD
        return -1, np.nan, EntryKind.NONE, status, False, start + 1
    if side * opening[first] <= side * limit:
        return first, opening[first], EntryKind.LIMIT_OPEN, Status.POSITION_CENSORED, False, start + 1

    expiry = start + working_minutes
    slot = first
    initial_session = windows[first] & required_windows
    while slot < boundary and minutes[slot] < expiry:
        # A gap cannot establish a no-touch or a later first fill.
        if minutes[slot] != start + slot - first:
            break
        if required_windows and not (windows[slot] & initial_session):
            return -1, np.nan, EntryKind.NONE, Status.LIMIT_EXPIRED, False, minutes[slot]
        if min(side * opening[slot], side * assured_touch[slot]) <= side * limit:
            return slot, limit, EntryKind.LIMIT_TOUCH, Status.POSITION_CENSORED, False, minutes[slot] + 1
        if side * possible_touch[slot] <= side * limit:
            return -1, np.nan, EntryKind.NONE, Status.LIMIT_POSSIBLE_ONLY, True, -1
        slot += 1
    if slot - first < working_minutes:
        return -1, np.nan, EntryKind.NONE, Status.LIMIT_CENSORED, False, -1
    return -1, np.nan, EntryKind.NONE, Status.LIMIT_EXPIRED, False, expiry


@njit
def _record_uncertainty(gaps, index, event, clock, calendar_state, evidence_index):
    gaps[index]["order_decision"] = event["decision"]
    gaps[index]["side"] = event["side"]
    gaps[index]["status_at_uncertainty"] = event["status"]
    gaps[index]["uncertainty_reference"] = clock
    gaps[index]["exit_intent"] = event["exit_decision"]
    gaps[index]["exit_intent_at_uncertainty"] = event["exit_decision"]
    gaps[index]["resume_opening"] = -1
    gaps[index]["flat_available"] = -1
    gaps[index]["next_entry_at"] = -1
    gaps[index]["entry_order_start"] = event["working_start"]
    gaps[index]["entry_order_expiry"] = event["working_expiry"]
    gaps[index]["calendar_state"] = calendar_state
    gaps[index]["availability_evidence_index"] = evidence_index
    gaps[index]["modeled_close_quote"] = np.nan


@njit
def _calendar_at(boundary_states, boundary_evidence, boundary_gap_end, boundary):
    state = 0
    evidence_index = -1
    gap_end = -1
    if boundary >= 0 and boundary < len(boundary_states):
        state = boundary_states[boundary]
        evidence_index = boundary_evidence[boundary]
        gap_end = boundary_gap_end[boundary]
    return state, evidence_index, gap_end


@njit
def _first_nonclosed_gap(minutes, boundary_states, boundary_evidence, boundary_gap_end,
                         start_boundary, end_boundary):
    """Find the first OPEN/UNKNOWN gap before a later decision boundary."""
    cursor = start_boundary
    found_gap = False
    while cursor < end_boundary:
        if cursor < len(boundary_gap_end) and boundary_gap_end[cursor] >= 0:
            found_gap = True
            state = boundary_states[cursor]
            if state != 2:
                return cursor, state, boundary_evidence[cursor], found_gap
            next_block = np.searchsorted(minutes, boundary_gap_end[cursor])
            if next_block < cursor:
                return cursor, 0, boundary_evidence[cursor], found_gap
            cursor = next_block + 1
        else:
            cursor += 1
    return -1, 2, -1, found_gap


@njit
def _book(minutes, windows, first_trade, decisions, last_available, decision_windows,
          quotes, enter, leave, limits, guards, frame, start, end, restrict_entries, hma_family, protect_gaps,
          hold_ambiguous, boundary_states, boundary_evidence, boundary_gap_end):
    left = np.searchsorted(decisions, start)
    right = np.searchsorted(decisions, end)
    # A fill becomes known at its minute close, strictly before the cutoff.
    period_stop = np.searchsorted(minutes, end - 1)
    events = np.empty(np.count_nonzero(enter[left:right]), dtype=EVENT_DTYPE)
    gaps = np.empty(len(events) if protect_gaps else 0, dtype=GAP_DTYPE)
    written = 0
    gaps_written = 0
    position = -1
    position_boundary = -1
    uncertain = -1
    next_decision = start
    next_hma_day = -1
    # The strict minute delay consumes the first minute of a wider signal bar.
    working_minutes = max(1, frame - 1)

    for index in range(left, right):
        decision = decisions[index]
        first = first_trade[index]
        boundary = min(period_stop, last_available[index])
        if position >= 0 and last_available[index] != position_boundary:
            record = events[position]
            if protect_gaps:
                first_state, _, first_gap_end = _calendar_at(
                    boundary_states, boundary_evidence, boundary_gap_end, position_boundary)
                # A pending exit before a fully proved closure executes at its
                # first supported reopen quote; later gaps occur after that fill.
                if first_state == 2 and record["exit_decision"] >= 0:
                    opening = np.searchsorted(minutes, record["exit_decision"] + 1)
                    if (opening >= position_boundary and opening < period_stop
                            and first_gap_end >= 0 and minutes[opening] >= first_gap_end):
                        stamp = minutes[opening]
                        record["exit_minute"] = stamp
                        record["exit"] = quotes.market[int(record["side"] == 1)][opening]
                        record["exit_spread"] = quotes.spread[opening]
                        record["status"] = Status.CLOSED
                        record["known_at"] = stamp + 1
                        next_decision = stamp + 1
                        next_hma_day = stamp // 1440 + 6
                        position = -1
                if position >= 0 and uncertain < 0:
                    gap_index, calendar_state, evidence_index, found_gap = _first_nonclosed_gap(
                        minutes, boundary_states, boundary_evidence, boundary_gap_end,
                        position_boundary, last_available[index])
                    if gap_index >= 0:
                        uncertain = gaps_written
                        gap_clock = minutes[gap_index - 1] + 1 if gap_index > 0 else start
                        _record_uncertainty(gaps, uncertain, record, gap_clock,
                                            calendar_state, evidence_index)
                        gaps_written += 1
                    elif found_gap:
                        # Every crossed source gap is explicitly CLOSED.
                        position_boundary = last_available[index]
                    else:
                        # Missing binding data is never closure proof.
                        uncertain = gaps_written
                        gap_clock = minutes[position_boundary - 1] + 1 if position_boundary > 0 else start
                        _record_uncertainty(gaps, uncertain, record, gap_clock, 0, -1)
                        gaps_written += 1
            else:
                position = -1
        if decision < next_decision:
            continue

        if position >= 0:
            record = events[position]
            if uncertain >= 0:
                witness = gaps[uncertain]
                if witness["exit_intent"] < 0 and leave[index] == record["side"]:
                    witness["exit_intent"] = decision
                    record["exit_decision"] = decision
                if witness["exit_intent"] < 0:
                    continue
                opening = np.searchsorted(minutes, witness["exit_intent"] + 1)
                if opening >= period_stop:
                    continue
                stamp = minutes[opening]
                # A conservative flatten instruction frees the slot at the next supported opening.
                # The original order or exit through the missing interval remains unpriced.
                witness["resume_opening"] = stamp
                witness["flat_available"] = stamp + 1
                witness["modeled_close_quote"] = quotes.market[int(record["side"] == 1)][opening]
                next_decision = stamp + 1
                next_hma_day = stamp // 1440 + 6
                witness["next_entry_at"] = max(next_decision, next_hma_day * 1440) if hma_family else next_decision
                position = -1
                uncertain = -1
                if decision < next_decision:
                    continue
            elif leave[index] == record["side"] and record["exit_decision"] < 0:
                record["exit_decision"] = decision
                if first < boundary:
                    record["exit_minute"] = minutes[first]
                    record["exit"] = quotes.market[int(record["side"] == 1)][first]
                    record["exit_spread"] = quotes.spread[first]
                    record["status"] = Status.CLOSED
                    record["known_at"] = minutes[first] + 1
                    next_decision = minutes[first] + 1
                    next_hma_day = minutes[first] // 1440 + 6
                    position = -1
                continue
            else:
                continue

        side = enter[index]
        if not side or (hma_family and decision // 1440 < next_hma_day):
            continue
        required_windows = decision_windows[index] if restrict_entries else 0
        if restrict_entries and not required_windows:
            continue
        available = first < boundary and minutes[first] == decision + 1
        if available and restrict_entries and not (required_windows & windows[first]):
            continue

        quote_side = int(side == -1)
        record = events[written]
        record["decision"] = decision
        record["working_start"] = decision + 1
        record["working_expiry"] = decision + 1 + (working_minutes if hma_family else 1)
        record["known_at"] = -1
        record["entry_minute"] = -1
        record["exit_decision"] = -1
        record["exit_minute"] = -1
        record["side"] = side
        record["status"] = Status.UNAVAILABLE_OPEN
        record["entry_kind"] = EntryKind.NONE
        record["possible_touch"] = False
        record["limit"] = limits[quote_side][index] if hma_family else np.nan
        record["guard"] = guards[quote_side][index] if hma_family else np.nan
        record["entry"] = np.nan
        record["exit"] = np.nan
        record["entry_spread"] = np.nan
        record["exit_spread"] = np.nan
        calendar_state, evidence_index, gap_end = _calendar_at(
            boundary_states, boundary_evidence, boundary_gap_end, boundary)
        record["availability_state"] = calendar_state
        record["availability_evidence_index"] = evidence_index
        written += 1
        if not available:
            expiry = record["working_expiry"]
            if protect_gaps and calendar_state == 2 and expiry <= gap_end and expiry < end:
                record["status"] = Status.LIMIT_EXPIRED if hma_family else Status.UNAVAILABLE_OPEN
                record["known_at"] = expiry
            elif protect_gaps:
                record["status"] = Status.LIMIT_CENSORED if hma_family else Status.POSITION_CENSORED
                if hold_ambiguous:
                    position = written - 1
                    position_boundary = last_available[index]
                    uncertain = gaps_written
                    _record_uncertainty(gaps, uncertain, record, record["working_start"],
                                        calendar_state, evidence_index)
                    gaps_written += 1
                    next_decision = max(next_decision, record["working_start"])
            continue

        record["working_start"] = minutes[first]
        record["working_expiry"] = minutes[first] + (working_minutes if hma_family else 1)
        record["availability_state"] = 1
        record["availability_evidence_index"] = -1
        if hma_family:
            fill, price, kind, status, possible, known = _limit_order(
                minutes, quotes.opening[quote_side], quotes.possible_touch[quote_side], quotes.assured_touch[quote_side],
                windows, required_windows, first, boundary, working_minutes, record["limit"], record["guard"], side,
            )
        else:
            fill, price = first, quotes.market[quote_side][first]
            kind, status, possible, known = EntryKind.MARKET, Status.POSITION_CENSORED, False, minutes[first] + 1
        record["known_at"] = known
        record["status"] = status
        record["entry_kind"] = kind
        record["possible_touch"] = possible
        if known >= 0:
            next_decision = known
        elif status in (Status.LIMIT_CENSORED, Status.LIMIT_POSSIBLE_ONLY):
            next_decision = minutes[boundary - 1] + 2
            if hold_ambiguous:
                # A possibly filled resting order uses the same slot as a confirmed position.
                position = written - 1
                position_boundary = last_available[index]
                uncertain = gaps_written
                calendar_state, evidence_index, _ = _calendar_at(
                    boundary_states, boundary_evidence, boundary_gap_end, position_boundary)
                _record_uncertainty(gaps, uncertain, record, minutes[first], calendar_state, evidence_index)
                gaps_written += 1
                next_decision = max(next_decision, minutes[first] + working_minutes)
        if fill >= 0:
            record["entry_minute"] = minutes[fill]
            record["entry"] = price
            record["entry_spread"] = quotes.spread[fill]
            position = written - 1
            position_boundary = last_available[index]
            # Subsequent rows establish maturity, even after a known opening.
            record["known_at"] = -1
    return events[:written], gaps[:gaps_written]


@njit
def book(minutes, windows, first_trade, decisions, last_available, decision_windows,
         quotes, enter, leave, limits, guards, frame, start, end, restrict_entries, hma_family):
    """Historical one-position replay, using the original source-block reset."""
    events, _ = _book(minutes, windows, first_trade, decisions, last_available, decision_windows,
                      quotes, enter, leave, limits, guards, frame, start, end, restrict_entries, hma_family,
                      False, False, np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.int32),
                      np.empty(0, dtype=np.int64))
    return events


def book_with_gap_recovery(minutes, windows, first_trade, decisions, last_available, decision_windows,
                           quotes, enter, leave, limits, guards, frame, start, end, restrict_entries, hma_family,
                           hold_ambiguous=True, boundary_states=None, boundary_evidence_indices=None,
                           boundary_gap_end_minutes=None):
    """Preserve clocks across source gaps; only explicit calendar evidence closes them."""
    size = len(minutes) + 1
    supplied = (boundary_states is not None, boundary_evidence_indices is not None,
                boundary_gap_end_minutes is not None)
    if any(supplied) and not all(supplied):
        raise ValueError("calendar states, evidence indices, and gap ends must be bound together")
    states = np.zeros(size, dtype=np.uint8) if not any(supplied) else np.asarray(boundary_states, dtype=np.uint8)
    evidence = (np.full(size, -1, dtype=np.int32) if not any(supplied)
                else np.asarray(boundary_evidence_indices, dtype=np.int32))
    gap_end = (np.full(size, -1, dtype=np.int64) if not any(supplied)
               else np.asarray(boundary_gap_end_minutes, dtype=np.int64))
    if len(states) != size or len(evidence) != size or len(gap_end) != size:
        raise ValueError("calendar boundary arrays must have one entry per source row plus the terminal boundary")
    if (np.any(states > 2) or np.any((states != 0) & (gap_end < 0))
            or np.any(evidence < -1)):
        raise ValueError("calendar boundary arrays contain invalid states or evidence references")
    return _book(minutes, windows, first_trade, decisions, last_available, decision_windows,
                 quotes, enter, leave, limits, guards, frame, start, end, restrict_entries, hma_family, True,
                 hold_ambiguous, states, evidence, gap_end)
