"""Opportunity-local HMA paths, matching and paired diagnostics."""

import numpy as np
from numba import njit

from .sleeve_replay import EVENT_DTYPE, Status, _limit_order


MARK_BARS = (3, 5, 10)
DAY = 24 * 60
WEEK = 7 * DAY
MONDAY_OFFSET = 3 * DAY  # 1970-01-01 was Thursday.
CLOCK_FIELDS = (
    "working_start", "working_expiry", "known_at", "entry_minute", "exit_decision", "exit_minute",
)
PRICE_FIELDS = ("entry", "exit", "entry_spread", "exit_spread")


def week_number(clocks):
    return (clocks + MONDAY_OFFSET) // WEEK


def match_key(clock, sessions, volatility):
    """One calendar week, UTC hour, session membership and 10% volatility bin."""
    if np.any(~np.isfinite(volatility) | (volatility <= 0)):
        raise ValueError("Matching requires positive decision-time volatility")
    bin_number = np.floor(np.log(volatility) / np.log(1.1)).astype(np.int64)
    if np.any(np.abs(bin_number) >= 512):
        raise ValueError("Matching volatility bin is outside the encoded domain")
    hour = (clock % DAY) // 60
    return ((week_number(clock) * 24 + hour) * 4 + sessions) * 1024 + bin_number + 512


def _shuffle_key(clock):
    """A fixed, outcome-independent ordering inside each matching stratum."""
    key = clock.astype(np.uint64)
    key = (key ^ (key >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    key = (key ^ (key >> 27)) * np.uint64(0x94d049bb133111eb)
    return key ^ (key >> 31)


def match_controls(signal_keys, signal_clocks, control_keys, control_clocks):
    """One-to-one match within strata. Return an index into controls or -1."""
    result = np.full(len(signal_keys), -1, dtype=np.int64)
    if not len(control_keys) or not len(signal_keys):
        return result
    signal_order = np.lexsort((_shuffle_key(signal_clocks), signal_keys))
    control_order = np.lexsort((_shuffle_key(control_clocks), control_keys))
    ordered_signals, ordered_controls = signal_keys[signal_order], control_keys[control_order]
    rank = np.arange(len(signal_order)) - np.searchsorted(ordered_signals, ordered_signals, side="left")
    slots = np.searchsorted(ordered_controls, ordered_signals, side="left") + rank
    possible = slots < len(ordered_controls)
    match = np.flatnonzero(possible)
    match = match[ordered_controls[slots[match]] == ordered_signals[match]]
    result[signal_order[match]] = control_order[slots[match]]
    return result


def transfer_geometry(source_close, source_atr, limit, guard, target_close, target_atr):
    ratio = target_atr / source_atr
    return target_close + (limit - source_close) * ratio, target_close + (guard - source_close) * ratio


@njit(cache=False)
def _entries(events, indices, minutes, sessions, decisions, first_trade, last_available,
             quotes, period_stop, frame):
    for i, index in enumerate(indices):
        record = events[i]
        decision, side = decisions[index], record["side"]
        first = first_trade[index]
        boundary = min(period_stop, last_available[index])
        if first >= boundary or minutes[first] != decision + 1:
            continue
        start = minutes[first]
        record["working_start"] = start
        record["working_expiry"] = start + max(1, frame - 1)
        quote_side = int(side == -1)
        fill, entry, kind, state, possible, known = _limit_order(
            minutes, quotes.opening[quote_side], quotes.possible_touch[quote_side], quotes.assured_touch[quote_side],
            sessions, 0, first, boundary, max(1, frame - 1), record["limit"], record["guard"], side,
        )
        record["entry_kind"], record["status"], record["possible_touch"] = kind, state, possible
        if fill >= 0:
            record["entry_minute"], record["entry"] = minutes[fill], entry
            record["entry_spread"] = quotes.spread[fill]
        elif known >= 0:
            record["known_at"] = known


def entry_paths(market, indices, sides, limits, guards, end):
    bars, minutes = market.bars, market.minutes
    if not (len(indices) == len(sides) == len(limits) == len(guards)):
        raise ValueError("Every intent needs a clock, side, limit and guard")
    if np.any(~np.isin(sides, (-1, 1)) | (sides * (limits - guards) <= 0)
              | ~np.isfinite(limits) | ~np.isfinite(guards)):
        raise ValueError("The HMA limit or guard has invalid geometry")
    events = np.zeros(len(indices), dtype=EVENT_DTYPE)
    for field in CLOCK_FIELDS:
        events[field] = -1
    for field in PRICE_FIELDS:
        events[field] = np.nan
    for field, value in (("decision", bars.decision[indices]), ("side", sides),
                         ("limit", limits), ("guard", guards)):
        events[field] = value
    events["availability_evidence_index"] = -1
    period_stop = np.searchsorted(minutes.clock, end - 1)
    _entries(events, indices, minutes.clock, minutes.session, bars.decision, bars.first_trade,
             bars.last_available, market.quotes["base"], period_stop, market.frame)
    return events


@njit(cache=False)
def _exits(events, indices, minutes, decisions, first_trade, last_available, quotes, period_stop,
           exit_indices_long, exit_indices_short):
    for i, index in enumerate(indices):
        record = events[i]
        fill = record["entry_minute"]
        if fill < 0:
            continue
        side = int(record["side"] == -1)
        exit_indices = exit_indices_short if side else exit_indices_long
        lo, hi = 0, len(exit_indices)
        while lo < hi:
            mid = (lo + hi) // 2
            if decisions[exit_indices[mid]] < fill + 1:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(exit_indices):
            continue
        exit_index = exit_indices[lo]
        stop = min(period_stop, last_available[index])
        if last_available[exit_index] != last_available[index]:
            continue
        slot = first_trade[exit_index]
        if slot >= stop:
            if decisions[exit_index] <= minutes[stop - 1] + 1:
                record["exit_decision"] = decisions[exit_index]
            continue
        record["exit_decision"] = decisions[exit_index]
        record["exit_minute"] = minutes[slot]
        record["exit"], record["exit_spread"] = quotes.market[1 - side][slot], quotes.spread[slot]
        record["known_at"], record["status"] = minutes[slot] + 1, Status.CLOSED


def exit_paths(market, indices, entry_events, leave, end):
    return exit_paths_at(market, indices, entry_events, np.flatnonzero(leave == 1),
                         np.flatnonzero(leave == -1), end)


def exit_paths_at(market, indices, entry_events, long_decisions, short_decisions, end):
    """Price each side's first eligible exit decision after the original fill."""
    bars, minutes = market.bars, market.minutes
    events = entry_events.copy()
    period_stop = np.searchsorted(minutes.clock, end - 1)
    _exits(events, indices, minutes.clock, bars.decision, bars.first_trade, bars.last_available,
           market.quotes["base"], period_stop, long_decisions, short_decisions)
    return events


def bps(events, pnl, execution):
    _, _, result = pnl(events, execution)
    known_nonfill = np.isin(events["status"], (Status.OPEN_BELOW_GUARD, Status.OPEN_ABOVE_GUARD, Status.LIMIT_EXPIRED))
    result[known_nonfill] = 0.
    if not np.array_equal(np.isfinite(result), events["known_at"] >= 0):
        raise ValueError("Payoff and maturity disagree")
    return result


def markouts(market, fills, end, fx_fee, *, ages=MARK_BARS):
    """Net executable markouts and raw midpoint moves from the fill-minute open."""
    clock, prices = market.minutes.clock, market.minutes.prices
    quotes, costs = market.quotes["base"], market.execution["base"]
    confirmed = np.flatnonzero(fills["entry_minute"] >= 0)
    slots = np.searchsorted(clock, fills["entry_minute"][confirmed])
    if np.any(slots >= len(clock)) or not np.array_equal(clock[slots], fills["entry_minute"][confirmed]):
        raise ValueError("Fill has no exact source minute")
    results = {}
    for age in ages:
        delta = age * market.frame
        target = slots + delta
        possible = np.flatnonzero(target < len(clock))
        target_clock = clock[target[possible]]
        possible = possible[(target_clock == clock[slots[possible]] + delta) & (target_clock + 1 < end)]
        opening, future, rows = slots[possible], target[possible], confirmed[possible]
        sides, entry = fills["side"][rows], fills["entry"][rows]
        exit_quote = np.where(sides == 1, quotes.market[1][future], quotes.market[0][future])
        move = sides * (exit_quote - entry)
        fees = fx_fee * (entry + exit_quote) if costs is None else (
            2 * costs.fee_usd_per_side / costs.contract.point_value_usd)
        mid_at_open = (prices["ask_open"][opening] + prices["bid_open"][opening]) / 2
        mid_later = (prices["ask_open"][future] + prices["bid_open"][future]) / 2
        net, mid = np.full(len(fills), np.nan), np.full(len(fills), np.nan)
        net[rows] = 10_000 * (move - fees) / entry
        mid[rows] = 10_000 * (sides * (mid_later - mid_at_open)) / mid_at_open
        results[f"net_{age}_bars"] = net
        results[f"opening_mid_{age}_bars"] = mid
    return results


def paired_weeks(clock, current, other):
    """Conditional comparison with a calendar-week clustered interval."""
    if not (len(clock) == len(current) == len(other)):
        raise ValueError("Paired diagnostic lost the common intent axis")
    joint = np.isfinite(current) & np.isfinite(other)
    difference = current[joint] - other[joint]
    count = len(difference)
    unresolved = len(joint) - count
    if not count:
        return {"pairs": len(joint), "jointly_priced": 0, "unresolved": unresolved, "weeks": []}
    weeks, group = np.unique(week_number(clock[joint]), return_inverse=True)
    totals, counts = np.bincount(group, weights=difference), np.bincount(group)
    mean = float(difference.mean())
    clusters = len(weeks)
    interval = None
    if clusters > 1:
        residual = totals - counts * mean
        radius = 1.96 * float(np.sqrt((residual @ residual) * clusters / (clusters - 1))) / count
        interval = [mean - radius, mean + radius]
    return {
        "pairs": len(joint), "jointly_priced": count, "unresolved": unresolved,
        "mean_difference_bps": mean, "clustered_week_interval_95_bps": interval,
        "unresolved_mean_difference_to_erase_bps": float(-difference.sum() / unresolved) if unresolved else None,
        "weeks": [[int(week), int(rows), float(total)] for week, rows, total in zip(weeks, counts, totals, strict=True)],
    }
