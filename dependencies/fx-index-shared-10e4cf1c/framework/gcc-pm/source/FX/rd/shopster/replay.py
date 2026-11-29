"""Paper and fixed-Bid reference paths over supplied scheduled events."""

from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from itertools import groupby
from math import ceil, fsum, isfinite, sqrt
from numbers import Real
from typing import Literal

from .expansion import RATIOS, context
from .market import Bar, LevelMark, Tape
from .setups import State, held_features

FEE_RATE = 0.00005
INTENDED_USD = 1.0
BASE_CAPITAL = 2.0


@dataclass(frozen=True, slots=True)
class Decisions:
    pair: str
    frame: int
    rows: tuple[State, ...]
    by_side: dict[int, tuple[State, ...]] = field(init=False, repr=False)
    clocks: dict[int, tuple[datetime, ...]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        previous = None
        ids = set()
        for row in self.rows:
            if row.pair != self.pair or row.frame != self.frame or row.side not in (-1, 1):
                raise ValueError("foreign decision in frame")
            if row.identity in ids or (previous is not None and row.decision < previous):
                raise ValueError("duplicate or unordered decision")
            if row.point is not None and not (row.point.bar.end == row.decision >= row.point.bar.known_at):
                raise ValueError("decision uses an unpublished or different bar")
            ids.add(row.identity)
            previous = row.decision
        by_side = {side: tuple(row for row in self.rows if row.side == side) for side in (-1, 1)}
        object.__setattr__(self, "by_side", by_side)
        object.__setattr__(self, "clocks", {side: tuple(row.decision for row in rows) for side, rows in by_side.items()})


@dataclass(frozen=True, slots=True)
class Fill:
    start: datetime
    known_at: datetime
    price: float
    usd_per_base: float | None
    quote_gain: float | None
    quote_loss: float | None
    spread: float | None
    event_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class ExitLot:
    fraction: float
    fill: Fill
    reason: str


@dataclass(frozen=True, slots=True)
class Held:
    entry: State
    state: State
    filled: Fill
    features: tuple[float | None, ...]
    realized: tuple[ExitLot, ...] = ()
    fib_levels: tuple[float | None, ...] = ()

    @property
    def identity(self) -> str:
        return f"{self.entry.identity}@{self.state.identity}"

    @property
    def remaining_fraction(self) -> float:
        return _remaining(self.realized)


@dataclass(frozen=True, slots=True)
class ContextExit:
    """A supplied discretionary exit policy with optional fixed protection."""

    rule: Callable[[Held], float]
    swing_stop: bool
    modeled_m1: bool = False


@dataclass(frozen=True, slots=True)
class Trade:
    opportunity: str
    status: Literal["CLOSED", "ENTRY_NONFILL", "UNSUPPORTED"]
    reason: str
    matured: datetime | None
    entry: Fill | None = None
    exit: Fill | None = None
    net: float | None = None
    stress: float | None = None
    reference: float | None = None
    held: tuple[Held, ...] = ()
    exit_lots: tuple[ExitLot, ...] = ()
    fib_levels: tuple[float | None, ...] = ()


def _remaining(realized: Iterable[ExitLot]) -> float:
    return 1 - fsum(lot.fraction for lot in realized)


def check_exit_fraction(value: float) -> float:
    """Validate an exit rule's fraction of the outstanding position."""
    if not isinstance(value, Real) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError("exit rule must return a finite fraction between 0 and 1")
    return float(value)


def _fill(bar: Bar, price: float, pair: str, *, buy: bool, intrabar: bool = False,
          mark: LevelMark | None = None, reference: bool = False) -> Fill:
    if reference:
        return Fill(bar.start, bar.known_at, price, None, None, None, None, bar.open_event_at)
    known_at = bar.known_at
    event_at = None if intrabar else bar.opening_at
    if mark is not None:
        conversion, spread = mark.conversion, mark.spread
        known_at = max(known_at, mark.known_at)
        event_at = mark.event_at
    elif intrabar:
        conversion = bar.stop_conversion
        spread = bar.stop_spread
    else:
        conversion, spread = bar.open_conversion, bar.ask.open - bar.bid.open
    if pair.endswith("USD"):
        return Fill(bar.start, known_at, price, price, 1.0, 1.0, spread, event_at)
    if pair.startswith("USD") and not intrabar:
        return Fill(bar.start, known_at, price, 1.0, 1 / bar.ask.open, 1 / bar.bid.open, spread, event_at)
    if conversion is None:
        return Fill(bar.start, known_at, price, None, None, None, spread, event_at)
    base = 1.0 if pair.startswith("USD") else (conversion.base_ask if buy else conversion.base_bid)
    return Fill(
        bar.start, max(known_at, conversion.known_at), price, base,
        conversion.quote_gain, conversion.quote_loss, spread, event_at,
    )


def _paper_pnl(entry: Fill, exits: tuple[ExitLot, ...], side: int) -> tuple[float | None, float | None]:
    if entry.usd_per_base is None or any(lot.fill.usd_per_base is None for lot in exits):
        return None, None
    units = INTENDED_USD / entry.usd_per_base
    fee = FEE_RATE * INTENDED_USD
    spread_drag = None if entry.spread is None else units * entry.spread * entry.quote_loss / 2
    usd_pnl = 0.0
    for lot in exits:
        mark = lot.fill
        quantity = units * lot.fraction
        fee += FEE_RATE * quantity * mark.usd_per_base
        quote_pnl = side * (mark.price - entry.price) * quantity
        usd_pnl += quote_pnl * (mark.quote_gain if quote_pnl >= 0 else mark.quote_loss)
        if spread_drag is not None:
            spread_drag = None if mark.spread is None else spread_drag + quantity * mark.spread * mark.quote_loss / 2
    net = usd_pnl - fee
    return net, None if spread_drag is None else net - spread_drag - fee


def _terminal(entry: State, opening: Fill, closing: Fill, reason: str,
              held: list[Held], maturity: datetime, reference: bool,
              realized: tuple[ExitLot, ...], levels: tuple[float | None, ...]) -> Trade:
    exits = (*realized, ExitLot(_remaining(realized), closing, reason))
    mature = max(maturity, opening.known_at, *(lot.fill.known_at for lot in exits))
    attrs = dict(held=tuple(held), exit_lots=exits, fib_levels=levels)
    if reference:
        risk = entry.point.tr20 / entry.point.bar.bid.close
        bars = max(ceil(90 / entry.frame), 12)
        gross = sum(lot.fraction * (lot.fill.price / opening.price - 1) for lot in exits)
        target = entry.side * gross / (risk * sqrt(bars))
        return Trade(entry.identity, "CLOSED", reason, mature, opening, closing, reference=target, **attrs)
    net, stress = _paper_pnl(opening, exits, entry.side)
    if net is None:
        return Trade(entry.identity, "UNSUPPORTED", "EXIT_CONVERSION", mature, opening, closing, **attrs)
    return Trade(entry.identity, "CLOSED", reason, mature, opening, closing, net, stress, **attrs)


def replay(tape: Tape, decisions: Decisions, entry: State, *,
           reference: bool = False, early_exit: Callable[[Held], bool] | None = None,
           last_exit: datetime | None = None, collect_held: bool = False,
           exit_rule: Callable[[Held], float] | None = None,
           context_exit: ContextExit | None = None) -> Trade:
    """Replay historical parent exits or a supplied context-driven policy."""
    if tape.pair != entry.pair or decisions.pair != entry.pair or decisions.frame != entry.frame:
        raise ValueError("replay inputs disagree on pair or decision frame")
    frozen_grid = 1 if entry.frame < 15 else 15
    native_m1 = tape.minutes == 1 and tape.stop_quote is not None
    modeled_m1 = context_exit is not None and context_exit.modeled_m1
    if modeled_m1 and (tape.minutes != 1 or native_m1 or not tape.pair.endswith("USD")):
        raise ValueError("modeled M1 requires a paired USD-quoted minute tape")
    if tape.minutes != frozen_grid and not (native_m1 or modeled_m1):
        raise ValueError("execution does not use the frozen grid")
    if context_exit is not None:
        if reference or early_exit is not None or exit_rule is not None or last_exit is not None:
            raise ValueError("context exit requires an independent paper path")
        if not callable(context_exit.rule):
            raise ValueError("context exit requires a callable policy")
        exit_rule = context_exit.rule
    if early_exit is not None and exit_rule is not None:
        raise ValueError("supply one exit rule per replay")
    if reference and (not entry.triggered or early_exit is not None or exit_rule is not None or collect_held):
        raise ValueError("Bid reference replay is reserved for comparator triggers")
    if not entry.eligible or entry.point is None or not entry.point.tr20 or entry.stop is None:
        return Trade(entry.identity, "UNSUPPORTED", "PARENT_STATE", None)
    basis = None if entry.geometry is None else entry.geometry.expansion
    levels = basis.levels(entry.side) if basis is not None else (None,) * len(RATIOS)
    index = tape.next_index(entry.decision)
    if last_exit is not None and (index == len(tape.slots) or tape.starts[index] > last_exit):
        return Trade(entry.identity, "ENTRY_NONFILL", "TERMINAL_CAP", entry.decision, net=0.0, stress=0.0, fib_levels=levels)
    if index == len(tape.slots):
        return Trade(entry.identity, "UNSUPPORTED", "ENTRY_SLOT", None, fib_levels=levels)
    parent_index, parent_reason = len(tape.slots), None
    if context_exit is None:
        deadline = tape.starts[index] + timedelta(minutes=max(90, 12 * entry.frame))
        parent_index, parent_reason = tape.next_index(deadline, strictly_later=False), "DEADLINE"
        if last_exit is not None and (
            parent_index == len(tape.slots) or tape.starts[parent_index] > last_exit
        ):
            return Trade(entry.identity, "ENTRY_NONFILL", "TERMINAL_CAP", entry.decision,
                         net=0.0, stress=0.0, fib_levels=levels)
    first = tape.slots[index].bar
    if first is None:
        return Trade(entry.identity, "UNSUPPORTED", "ENTRY_EVIDENCE", None, fib_levels=levels)
    side = entry.side
    price = first.bid.open if reference or side == -1 else first.ask.open
    stop_open = first.bid.open if reference or side == 1 else first.ask.open
    breaches_at_open, _ = first.stop_hits(side, entry.stop, reference=reference)
    if not first.open_fill or breaches_at_open:
        return Trade(entry.identity, "ENTRY_NONFILL", "ENTRY_REFUSED", first.known_at, net=0.0, stress=0.0, fib_levels=levels)
    opening = _fill(first, price, tape.pair, buy=side == 1, reference=reference)
    if not reference and opening.usd_per_base is None:
        return Trade(entry.identity, "UNSUPPORTED", "ENTRY_CONVERSION", opening.known_at, opening, fib_levels=levels)

    held = []
    realized: list[ExitLot] = []
    stop = entry.stop
    swing_stop = context_exit is None or context_exit.swing_stop
    furthest = side * stop_open
    seen_power = side * entry.point.pressure > 0
    reduction_index = len(tape.slots)
    reduction_fraction = 0.0
    unknown_index = len(tape.slots)
    position_known = first.known_at
    mature = opening.known_at

    def finish(mark: Fill, reason: str) -> Trade:
        return _terminal(entry, opening, mark, reason, held, mature, reference, tuple(realized), levels)

    def unresolved(reason: str) -> Trade:
        return Trade(entry.identity, "UNSUPPORTED", reason, None, opening,
                     held=tuple(held), exit_lots=tuple(realized), fib_levels=levels)

    best, worst = 0.0, 0.0
    states = decisions.by_side[side]
    clock = decisions.clocks[side]
    cursor = bisect_right(clock, entry.decision)
    for slot_index in range(index, len(tape.slots)):
        slot = tape.slots[slot_index]
        bar = slot.bar
        for state in states[cursor:bisect_right(clock, slot.start)]:
            cursor += 1
            if state.decision < position_known:
                continue
            if state.point is None:
                unknown_index = min(unknown_index, tape.next_index(state.decision))
                continue
            if context_exit is None:
                pressure = side * state.point.pressure
                seen_power |= pressure > 0
                if seen_power and pressure < 0:
                    next_index = tape.next_index(state.decision)
                    if next_index < parent_index:
                        parent_index, parent_reason = next_index, "FADE"
            if (
                (collect_held or early_exit is not None or exit_rule is not None) and parent_reason in (None, "DEADLINE")
                and parent_index > slot_index and reduction_index == len(tape.slots)
                and unknown_index == len(tape.slots) and state.decision >= mature
            ):
                features = held_features(state, entry)
                if features is not None:
                    elapsed = (state.decision - opening.start).total_seconds() / (60 * entry.frame)
                    scale = state.point.tr20
                    quote = state.point.bar.bid.close if side == 1 else state.point.bar.ask.close
                    fib = context(levels, side=side, quote=quote, furthest=furthest, tr20=scale)
                    sample = Held(entry, state, opening, (
                        *features, elapsed, best / scale, worst / scale, _remaining(realized), *fib,
                    ), tuple(realized), levels)
                    if collect_held:
                        held.append(sample)
                    if exit_rule is not None:
                        amount = check_exit_fraction(exit_rule(sample))
                    else:
                        amount = 1.0 if early_exit is not None and early_exit(sample) else 0.0
                    if amount:
                        reduction_fraction = amount
                        reduction_index = tape.next_index(state.decision)
        if bar is None:
            return unresolved("HELD_EVIDENCE")
        position_known = max(position_known, bar.known_at)
        mature = max(mature, bar.known_at)
        exit_ohlc = bar.bid if reference or side == 1 else bar.ask
        adverse = exit_ohlc.low if side == 1 else exit_ohlc.high
        favorable = exit_ohlc.high if side == 1 else exit_ohlc.low
        gap_stop, touched = bar.stop_hits(side, stop, reference=reference) if swing_stop else (False, False)
        if not reference and gap_stop and slot_index != index:
            if bar.open_fill:
                return finish(_fill(bar, exit_ohlc.open, tape.pair, buy=side == -1), "STOP_OPEN")
            parent_index, parent_reason = slot_index + 1, "STOP_PENDING"
            reduction_index = len(tape.slots)
        elif parent_index <= slot_index or slot.start == last_exit:
            reason = parent_reason if parent_index <= slot_index else "END"
            if bar.open_fill:
                return finish(_fill(bar, exit_ohlc.open, tape.pair, buy=side == -1, reference=reference), reason)
            reduction_index = len(tape.slots)
        elif unknown_index <= slot_index:
            return unresolved("HELD_CLOCK_OR_FEATURES")
        elif reduction_index == slot_index:
            if bar.open_fill:
                close = _fill(bar, exit_ohlc.open, tape.pair, buy=side == -1)
                quantity = _remaining(realized) * reduction_fraction
                lot = ExitLot(quantity, close, "RULE_REDUCTION")
                if reduction_fraction == 1 or _remaining((*realized, lot)) <= 0:
                    return finish(close, "RULE_EXIT" if exit_rule is not None else "LEARNED")
                if quantity > 0:
                    realized.append(lot)
                    mature = max(mature, close.known_at)
            reduction_index = len(tape.slots)
        if touched:
            if reference:
                target = tape.next_index(bar.end)
                if target <= parent_index:
                    parent_index, parent_reason = target, "BID_STOP_REFERENCE"
            elif not gap_stop:
                if tape.stop_quote is None:
                    stop_mark = next((mark for mark in bar.level_marks
                                      if (mark.kind, mark.side, mark.level) == ("STOP", side, stop)), None)
                else:
                    stop_mark = tape.stop_quote(bar, side, stop)
                    if (not isinstance(stop_mark, LevelMark)
                            or (stop_mark.kind, stop_mark.side, stop_mark.level) != ("STOP", side, stop)
                            or not bar.opening_at < stop_mark.event_at < bar.end
                            or stop_mark.spread is None):
                        return unresolved("STOP_QUOTE_EVIDENCE")
                fill = _fill(bar, stop, tape.pair, buy=side == -1, intrabar=True, mark=stop_mark)
                if modeled_m1 and stop_mark is None:
                    return finish(replace(fill, spread=None), "STOP_MODELED")
                return finish(fill, "STOP")
        furthest = max(furthest, side * favorable)
        best = max(best, side * (favorable - opening.price))
        worst = min(worst, side * (adverse - opening.price))
        if last_exit is not None and slot.start == last_exit:
            break
    return unresolved("OPEN_AT_END" if context_exit is not None else "NO_TERMINAL_DISPOSITION")


def exit_target(parent: Trade, alternative: Trade) -> tuple[float, datetime] | None:
    if parent.opportunity != alternative.opportunity or parent.entry != alternative.entry:
        raise ValueError("counterfactual paths must have identical starting fills")
    if parent.fib_levels != alternative.fib_levels:
        raise ValueError("counterfactual paths use different Fib geometry")
    if parent.status != "CLOSED" or alternative.status != "CLOSED" or parent.net is None or alternative.net is None:
        return None
    return (parent.net - alternative.net) / INTENDED_USD, max(parent.matured, alternative.matured)


@dataclass(frozen=True, slots=True)
class BookResult:
    state: State
    trade: Trade | None
    disposition: str


def book(tape: Tape, decisions: Decisions, *,
         accept_alpha: Callable[[State], bool], accept_gamma: Callable[[State], bool],
         close_gamma: Callable[[Held], bool] | None = None,
         start: datetime | None = None, end: datetime | None = None,
         last_exit: datetime | None = None, collect_gamma_held: bool = False,
         exit_rule: Callable[[Held], float] | None = None,
         full_state_entry: bool = False) -> Iterator[BookResult]:
    """Replay one slot with either comparator priority or full-state Gamma decisions."""
    if start is not None and end is not None and start >= end:
        raise ValueError("empty book entry window")
    if close_gamma is not None and exit_rule is not None:
        raise ValueError("supply one Gamma exit rule")
    if last_exit is not None:
        terminal_index = tape.next_index(last_exit, strictly_later=False)
        if terminal_index == len(tape.starts) or tape.starts[terminal_index] != last_exit:
            raise ValueError("terminal close must be on the exact scheduled grid")
        if end is not None and last_exit >= end:
            raise ValueError("terminal close lies outside the book window")
    capital = BASE_CAPITAL
    known_free = tape.start
    used = set()
    blocked = False

    def alpha_route(row: State) -> bool:
        return row.triggered and not full_state_entry

    active = (row for row in decisions.rows if (start is None or row.decision >= start)
              and (end is None or row.decision < end))
    for _, batch in groupby(active, key=lambda row: row.decision):
        for row in sorted(batch, key=lambda row: (not alpha_route(row), row.identity)):
            if not row.eligible:
                continue
            if row.episode is None:
                raise ValueError("eligible book row lacks episode identity")
            if row.episode in used:
                yield BookResult(row, None, "OCCUPIED_OR_RESERVED")
                continue
            if blocked:
                yield BookResult(row, None, "UNRESOLVED_EXPOSURE")
                continue
            if row.decision < known_free or capital < INTENDED_USD * (1 + FEE_RATE):
                yield BookResult(row, None, "OCCUPIED_OR_RESERVED")
                continue
            route_to_alpha = alpha_route(row)
            accepted = accept_alpha(row) if route_to_alpha else accept_gamma(row)
            if not accepted:
                yield BookResult(row, None, "REJECTED")
                continue
            used.add(row.episode)
            trade = replay(tape, decisions, row, early_exit=None if route_to_alpha else close_gamma, last_exit=last_exit,
                           collect_held=collect_gamma_held and not route_to_alpha,
                           exit_rule=None if route_to_alpha else exit_rule)
            if trade.status == "UNSUPPORTED":
                blocked = True
            else:
                known_free = trade.matured
                capital += trade.net
            yield BookResult(row, trade, trade.status)
