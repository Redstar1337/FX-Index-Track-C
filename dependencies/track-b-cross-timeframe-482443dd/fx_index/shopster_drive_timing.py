"""Measure the prior drive and test a later, causal MACD turn."""

from dataclasses import dataclass
from math import isclose
from statistics import mean

import numpy as np

from .sessions import entry_sessions
from .shopster import playbook
from .shopster_pilot_ticks import UNIT, timestamp
from .shopster_tick_entry import Intent, RANGE, in_band


FEATURES = (
    "drive_size", "drive_efficiency", "reaction_size", "reaction_efficiency",
    "macd_excursion", "retest_decay",
)
TIMING_EPSILON = 1e-12


@dataclass(frozen=True, slots=True)
class Shape:
    approach_bar: int
    drive_size: float
    drive_efficiency: float
    reaction_size: float
    reaction_efficiency: float
    macd_excursion: float
    retest_decay: float
    prior_extreme: float
    retest_extreme: float
    comparable_closes: int


def _efficiency(closes, direction):
    distance = sum(abs(right - left) for left, right in zip(closes, closes[1:]))
    return direction * (closes[-1] - closes[0]) / distance if distance else 0.0


def shape_at_first_turn(case, pivots):
    tape, watch, intent = case.tape, case.episode, case.price_intent
    start = max(0, watch.a_bar - playbook.MAX_SETUP_BARS)
    approach = next((i for i, side in reversed(pivots)
                     if start <= i < watch.a_bar and side == -watch.side
                     and tape.closes[i + 3] <= watch.a_known), None)
    if approach is None or watch.incoming is None:
        return None
    side = watch.side
    a, b, c = watch.a_bar, watch.b_bar, intent.c_quote
    if not tape.closes[b] <= c < intent.quote or watch.b_known >= intent.quote:
        raise ValueError("Invalid drive or retest clock")
    p = tape.bars[approach]
    drive = [bar.close for bar in tape.bars[approach:a + 1]]
    rebound = [bar.close for bar in tape.bars[a:b + 1]]
    first = min(side * value for value in tape.macd[approach:a + 1])
    if not isclose(first, watch.incoming, rel_tol=0, abs_tol=TIMING_EPSILON):
        raise ValueError("The reconstructed approach differs from the first MACD leg")
    last = int(np.searchsorted(tape.closes, c, side="right"))
    span = side * (watch.b - watch.a)
    comparable = []
    for i in range(b + 1, last):
        quote = tape.closes[i]
        if quote <= tape.closes[b] or (i + 1 < last and tape.closes[i + 1] == quote):
            continue
        price = int(tape.ticks[quote, 1])
        if 100 * side * (watch.b - price) >= 61 * span:
            comparable.append(side * tape.macd[i])
    second = min([intent.c_macd, *comparable])
    favorable_pivot = p.high if side == 1 else p.low
    macd_unit = RANGE / UNIT
    return Shape(
        approach, side * (favorable_pivot - watch.a) / RANGE,
        _efficiency(drive, -side), span / RANGE, _efficiency(rebound, side),
        (side * tape.macd[approach] - first) / macd_unit, (second - first) / macd_unit,
        first, second, len(comparable),
    )


def _midrank(sorted_values, value):
    left, right = np.searchsorted(sorted_values, value, side="left"), np.searchsorted(sorted_values, value, side="right")
    return float((left + right) / (2 * len(sorted_values)))


def shape_scores(shape, reference):
    if shape is None:
        return None, None
    drive_size, drive_path, reaction_size, reaction_path, excursion, decay = (
        _midrank(reference[field], getattr(shape, field)) for field in FEATURES
    )
    drive, reaction, momentum = (drive_size + drive_path) / 2, (reaction_size + reaction_path) / 2, (excursion + decay) / 2
    return mean((drive, reaction)), mean((drive, reaction, momentum))


@dataclass(frozen=True, slots=True)
class Turn:
    reason: str
    confirmed_quote: int | None = None
    intent: Intent | None = None


def next_sustained_turn(case):
    """Compare distinct committed updates at the fixed first-decision price."""
    tape, episode, first = case.tape, case.episode, case.price_intent
    ticks = tape.ticks
    side = episode.side
    stop_column = 1 if side == 1 else 2
    last_ms = int(ticks[first.quote, 0])
    start_at = timestamp(last_ms)
    committed = int(np.searchsorted(tape.closes, first.quote, side="right"))
    previous_main = side * tape.preview(committed, first.price)
    previous_bid = first.price
    qualifying, checked = 0, first.quote + 1
    while committed < len(tape.closes):
        update = int(tape.closes[committed])
        event_ms = int(ticks[update, 0])
        if update >= episode.end:
            break
        # Inspect the intervening ordered quotes before accepting this state.
        for i in range(checked, update + 1):
            if not entry_sessions(start_at, timestamp(ticks[i, 0])):
                return Turn("SESSION_ENDED")
            if side * (int(ticks[i, stop_column]) - episode.stop) <= 0:
                return Turn("PROTECTION_TOUCHED_WHILE_WAITING")
            if side * (int(ticks[i, 1]) - first.c_price) < 0:
                return Turn("C_REPLACED_WHILE_WAITING")
        checked = update + 1
        committed = int(np.searchsorted(tape.closes, update, side="right"))
        if event_ms == last_ms:
            continue
        last_ms = event_ms
        bid = int(ticks[update, 1])
        main = side * tape.preview(committed, first.price)
        qualifying = qualifying + 1 if main > previous_main + TIMING_EPSILON else 0
        moved = side * (bid - previous_bid) > 0
        previous_main, previous_bid = main, bid
        if qualifying < 2 or not moved:
            continue
        if (not in_band(side, bid, episode.a, episode.b)
                or (side * (first.c_price - episode.a) < 0 and side * (bid - episode.a) <= 0)):
            return Turn("TURN_OUTSIDE_BAND", update)
        return Turn("CONFIRMED_SUSTAINED_TURN", update, Intent(
            update, bid, first.c_quote, first.c_price, first.c_macd, side * tape.preview(committed, bid),
        ))
    for i in range(checked, min(episode.end, len(ticks))):
        if not entry_sessions(start_at, timestamp(ticks[i, 0])):
            return Turn("SESSION_ENDED")
        if side * (int(ticks[i, stop_column]) - episode.stop) <= 0:
            return Turn("PROTECTION_TOUCHED_WHILE_WAITING")
        if side * (int(ticks[i, 1]) - first.c_price) < 0:
            return Turn("C_REPLACED_WHILE_WAITING")
    return Turn("NO_SUSTAINED_TURN_BEFORE_WATCH_END")


def response_to_reference(ticks, episode, fill):
    if fill.status != "ELIGIBLE_QUOTE":
        return None, None
    side = episode.side
    prices = side * ticks[fill.quote + 1:episode.end + 1, 1 if side == 1 else 2]
    breaches = np.flatnonzero((prices >= side * episode.b) | (prices <= side * episode.stop))
    if not len(breaches):
        return "NEITHER_BY_WATCH_END", None
    step = int(breaches[0])
    return ("B_TOUCHED_FIRST" if prices[step] >= side * episode.b else "PROTECTION_TOUCHED_FIRST",
            fill.quote + 1 + step)
