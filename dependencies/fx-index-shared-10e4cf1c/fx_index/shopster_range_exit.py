"""Range-clock transfer of Shopster's fixed held exits for the quote pilot.

This applies the existing frozen protection stop and reference
HOLD/REDUCE/CLOSE rule to completed range-bar context points. It is a
range-clock transfer of those fixed exits, not Shopster's private rules.
Paired quotes price entries, stops, and releases. No trailing or time exit is
added.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .shopster import expansion, indicators, replay
from .shopster_positions import STARTING_UNITS, context_action
from .shopster_pilot_ticks import UNIT
from .shopster_tick_entry import Episode, Intent, QuoteResult, RangeTape


_TICK = 1 / UNIT
_RELEASE_POLICY = "first_paired_quote_with_utc_ms_strictly_after_context"


@dataclass(frozen=True, slots=True)
class PreparedRangeBar:
    """One completed range candle and its first/completing paired quote rows."""

    quote: int
    start_quote: int
    point: indicators.Point
    prior: indicators.Point


@dataclass(frozen=True, slots=True)
class PreparedRangeExit:
    """Completed range points indexed by their observed closing quote row."""

    bars: tuple[PreparedRangeBar, ...]
    by_quote: dict[int, tuple[PreparedRangeBar, ...]]
    tick_count: int
    tape_identity: int


def prepare(tape: RangeTape) -> PreparedRangeExit:
    """Prepare the causal indicator point for every observed completed bar."""
    if tape.ticks.ndim != 2 or tape.ticks.shape[1] != 3:
        raise ValueError("range exits require timestamp/Bid/Ask paired quotes")
    if len(tape.ticks) and np.any(np.diff(tape.ticks[:, 0]) < 0):
        raise ValueError("paired quote clocks must be ordered")
    if len(tape.bars) != len(tape.detector.slots):
        raise ValueError("range candles and detector slots are not aligned")

    snapshots = indicators.snapshots(tape.detector.slots, tape.detector.minutes)
    points = tuple(row.point for row in snapshots if row.point is not None)
    if len(points) != len(tape.bars):
        raise ValueError("every completed range candle must have one observed point")

    prepared = []
    by_quote: dict[int, list[PreparedRangeBar]] = {}
    previous_quote = 0
    for index, (candle, point) in enumerate(zip(tape.bars, points, strict=True)):
        quote = int(candle.quote)
        start_quote = 0 if index == 0 else previous_quote
        if not 0 <= start_quote <= quote < len(tape.ticks):
            raise ValueError("range candle closes outside the paired quote tape")
        prior = points[index - 1] if index else point
        row = PreparedRangeBar(quote, start_quote, point, prior)
        prepared.append(row)
        by_quote.setdefault(quote, []).append(row)
        previous_quote = quote

    return PreparedRangeExit(tuple(prepared),
                             {quote: tuple(rows) for quote, rows in by_quote.items()},
                             len(tape.ticks), id(tape))


def _context_fields(context) -> dict:
    if isinstance(context, dict):
        return dict(context)
    return {
        "close": context.close,
        "macd": context.macd,
        "pressure": context.pressure,
        "macd_change": context.macd_change,
        "k": context.k,
        "d": context.d,
        "favorable_since_entry": context.favorable_since_entry,
        "given_back_ratio": context.given_back_ratio,
        "ema_adverse": context.ema_adverse,
        "rads_adverse": context.rads_adverse,
    }


def _unpriced(status: str, reason: str) -> dict:
    return {
        "status": status,
        "reason": reason,
        "known_cash": None,
        "cash_usd": None,
        "cash_complete": False,
        "evidence_ms": None,
        "entry_ms": None,
        "flat_ms": None,
        "entry": None,
        "exits": [],
        "remaining_units": STARTING_UNITS,
        "release_policy": _RELEASE_POLICY,
        "release_clock": None,
        "release_clocks": [],
    }


def _pair(tape: RangeTape, quote: int) -> tuple[int, int, int]:
    row = tape.ticks[quote]
    stamp, bid, ask = (int(value) for value in row)
    if bid <= 0 or ask <= bid:
        raise ValueError("exit requires a positive, non-crossed paired quote")
    return stamp, bid, ask


def value(tape: RangeTape, prepared: PreparedRangeExit, episode: Episode,
          intent: Intent | None, fill_quote: QuoteResult | None) -> dict:
    """Value one filled intent with two equal-notional slices.

    `known_cash` is realized net USD divided by the pinned intended USD. While
    held, it includes only observed entry fees and realized reductions; no
    terminal mark is invented. Context decisions wait for the first paired
    quote with a strictly later UTC-millisecond clock. A stop touch on that
    same quote closes the remainder first.
    """
    if prepared.tick_count != len(tape.ticks) or prepared.tape_identity != id(tape):
        raise ValueError("prepared range points belong to a different quote tape")
    if intent is None or fill_quote is None:
        return _unpriced("UNPRICED_ENTRY", "NO_PAIRED_ENTRY_FILL")
    if fill_quote.status != "ELIGIBLE_QUOTE" or fill_quote.quote is None or fill_quote.price is None:
        return _unpriced("UNPRICED_ENTRY", fill_quote.status)
    if episode.side not in (-1, 1):
        raise ValueError("episode side must be long or short")
    if not 0 <= intent.quote < len(tape.ticks):
        raise ValueError("intent quote is outside the paired quote tape")
    if not 0 <= fill_quote.quote < len(tape.ticks):
        raise ValueError("entry fill quote is outside the paired quote tape")

    entry_quote = int(fill_quote.quote)
    entry_ms, entry_bid_i, entry_ask_i = _pair(tape, entry_quote)
    intent_ms = int(tape.ticks[intent.quote, 0])
    if entry_quote <= intent.quote or entry_ms <= intent_ms:
        raise ValueError("entry fill quote and UTC clock must be strictly after its intent")
    expected_entry_i = entry_ask_i if episode.side == 1 else entry_bid_i
    if (int(fill_quote.price) != expected_entry_i
            or fill_quote.bid != entry_bid_i or fill_quote.ask != entry_ask_i):
        raise ValueError("entry fill differs from its paired Bid/Ask quote")
    entry_price = expected_entry_i / UNIT
    stop = int(episode.stop) / UNIT
    if not isfinite(entry_price) or entry_price <= 0 or stop <= 0:
        raise ValueError("entry and frozen protection stop must be positive")
    entry_protection_i = entry_bid_i if episode.side == 1 else entry_ask_i
    if episode.side * (entry_protection_i - int(episode.stop)) <= 0:
        raise ValueError("eligible entry quote already touches frozen protection")

    intended_usd = replay.INTENDED_USD
    units_per_slice = intended_usd / (STARTING_UNITS * entry_price)
    slice_notional = intended_usd / STARTING_UNITS
    entry_fee = replay.FEE_RATE * intended_usd
    cash_usd = -entry_fee
    evidence_ms = entry_ms
    remaining = STARTING_UNITS
    entry = {
        "quote_index": entry_quote,
        "utc_ms": entry_ms,
        "quote_side": "ask" if episode.side == 1 else "bid",
        "price": entry_price,
        "bid": entry_bid_i / UNIT,
        "ask": entry_ask_i / UNIT,
        "units": STARTING_UNITS,
        "slice_notional_usd": slice_notional,
        "notional_usd": intended_usd,
        "fee_usd": entry_fee,
    }
    levels = expansion.ExpansionBasis(
        int(episode.a) / UNIT,
        episode.side * (int(episode.b) - int(episode.a)) / UNIT,
        _TICK,
    ).levels(episode.side)

    # Bid geometry matches ReferenceReplay on both sides. Start at the actual
    # entry mark, then observe only paired Bid quotes after the entry row; this
    # isolates the post-entry excursion even inside an overlapping range bar.
    furthest = episode.side * entry_price
    exits: list[dict] = []
    release_clocks: list[dict] = []
    pending: dict | None = None
    flat_ms: int | None = None

    def realize(quote: int, kind: str, units: int, *, context=None,
                release: dict | None = None) -> None:
        nonlocal cash_usd, evidence_ms, remaining, flat_ms
        stamp, bid_i, ask_i = _pair(tape, quote)
        price_i = bid_i if episode.side == 1 else ask_i
        price = price_i / UNIT
        gross = episode.side * (price - entry_price) * units_per_slice * units
        fee = replay.FEE_RATE * units_per_slice * units * price
        net = gross - fee
        cash_usd += net
        evidence_ms = stamp
        remaining -= units
        if remaining == 0:
            flat_ms = stamp
        exit_row = {
            "kind": kind,
            "quote_index": quote,
            "utc_ms": stamp,
            "event_ms": stamp,
            "quote_side": "bid" if episode.side == 1 else "ask",
            "bid": bid_i / UNIT,
            "ask": ask_i / UNIT,
            "price": price,
            "units": units,
            "gross_usd": gross,
            "fee_usd": fee,
            "net_usd": net,
        }
        if context is not None:
            exit_row["context"] = _context_fields(context)
        if release is not None:
            exit_row["context_quote_index"] = release["decision_quote_index"]
            exit_row["context_utc_ms"] = release["decision_utc_ms"]
            if release.get("status") == "RELEASED":
                exit_row["release_quote_index"] = quote
                exit_row["release_utc_ms"] = stamp
            else:
                exit_row["release_preempted_quote_index"] = quote
                exit_row["release_preempted_utc_ms"] = stamp
        if kind == "STOP_TOUCH":
            exit_row["stop_price"] = stop
            exit_row["overrode_context_release"] = release is not None
        exits.append(exit_row)

    for quote in range(entry_quote + 1, len(tape.ticks)):
        stamp, bid_i, ask_i = _pair(tape, quote)
        protective_i = bid_i if episode.side == 1 else ask_i

        # The fixed initial stop owns this quote before a scheduled context
        # release, including when both become actionable at the same quote.
        if episode.side * (protective_i / UNIT - stop) <= 0:
            if pending is not None:
                pending["status"] = "STOP_PREEMPTED"
                pending["preempted_quote_index"] = quote
                pending["preempted_utc_ms"] = stamp
                if stamp > pending["decision_utc_ms"]:
                    pending["quote_index"] = quote
                    pending["utc_ms"] = stamp
            realize(quote, "STOP_TOUCH", remaining,
                    context=None, release=pending)
            pending = None
            break

        # Bid-only excursion follows the existing reference geometry for long
        # and short positions. Ask is used only for short fills and protection.
        furthest = max(furthest, episode.side * (bid_i / UNIT))

        if pending is not None and stamp > pending["decision_utc_ms"]:
            action = pending["action"]
            units = remaining if action == "CLOSE" else 1
            pending.update(quote_index=quote, utc_ms=stamp, status="RELEASED")
            realize(quote, action, units, context=pending["context"], release=pending)
            pending = None
            if remaining == 0:
                break

        for bar in prepared.by_quote.get(quote, ()):
            # A context point is known at its completed candle's paired quote.
            # Bars at/before entry cannot make a post-entry decision.
            if bar.quote <= entry_quote or pending is not None:
                continue
            selected = context_action(bar.point, bar.prior, episode.side,
                                      remaining, levels, furthest)
            if selected is None:
                continue
            action, context = selected
            if action not in ("REDUCE", "CLOSE"):
                raise ValueError("reference context action must be REDUCE or CLOSE")
            if action == "REDUCE" and remaining <= 1:
                raise ValueError("reference REDUCE requires both starting slices")
            record = {
                "action": action,
                "decision_quote_index": quote,
                "decision_utc_ms": stamp,
                "quote_index": None,
                "utc_ms": None,
                "status": "PENDING",
                "context": _context_fields(context),
            }
            release_clocks.append(record)
            pending = record

    if pending is not None:
        pending["status"] = "UNRESOLVED_TAPE_END"

    if remaining == 0:
        status = "CLOSED"
        reason = exits[-1]["kind"]
    else:
        status = "UNRESOLVED"
        reason = ("NO_STRICTLY_LATER_PAIRED_QUOTE" if pending is not None
                  else "TAPE_END_HELD")
    release_clock = None
    if pending is not None:
        release_clock = {key: value for key, value in pending.items() if key != "context"}
        release_clock["policy"] = _RELEASE_POLICY

    return {
        "status": status,
        "reason": reason,
        "known_cash": cash_usd / intended_usd,
        "cash_usd": cash_usd,
        "cash_complete": remaining == 0,
        "evidence_ms": evidence_ms,
        "entry_ms": entry_ms,
        "flat_ms": flat_ms,
        "entry": entry,
        "exits": exits,
        "remaining_units": remaining,
        "release_policy": _RELEASE_POLICY,
        "release_clock": release_clock,
        "release_clocks": [dict(row) for row in release_clocks],
    }
