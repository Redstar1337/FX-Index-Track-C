"""Replay a frozen Shopster entry or a single held intervention."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .futures_costs import TICK_POINTS
from .shopster import indicators, opening_quote, replay
from .shopster_development import MINUTE
from .shopster_positions import (
    STARTING_UNITS, ExitFill, ReferenceReplay, TradePath, _observed_context, context_action,
)
from .shopster_replay import Outcome


def cash(reason, known_at):
    return Outcome("CASH", reason, known_at, 0.0)


def unsupported(reason):
    return Outcome("UNSUPPORTED", reason, None, None)


@dataclass(frozen=True, slots=True)
class HeldState:
    point: indicators.Point
    units: int
    mark_net: float | None
    favorable: float
    partial_extrema: bool
    reference_pending: str | None


@dataclass(frozen=True, slots=True)
class Trace:
    trade: TradePath
    states: tuple[HeldState, ...] = ()
    intervention: str | None = None


class ActionReplay(ReferenceReplay):
    """Use native exit cues with explicit opening priority and unresolved bounds."""

    def __init__(self, minutes, candles, execution, *, tick):
        super().__init__(minutes, candles, execution, tick=tick)
        self.minute_by_start = {slot.start: slot.bar for slot in minutes.slots}

    def protection(self, row, start, end):
        """Check the tape between two event clocks, including its exact minutes."""
        side, stop = row.signal.side, row.signal.stop
        while start < end:
            bar = self.minute_by_start.get(start)
            if bar is None or bar.known_at > start + MINUTE:
                return unsupported("PROTECTION_MINUTE_UNAVAILABLE")
            quote, possible, certain, _ = self._liquidation(bar, side)
            if side * (quote - stop) <= 0 or side * (certain - stop) <= 0:
                return cash("PROTECTION_BEFORE_ORDER", bar.known_at)
            if side * (possible - stop) <= 0:
                return unsupported("POSSIBLE_PROTECTION_BEFORE_ORDER")
            start += MINUTE
        return None

    def _mark(self, bar, side):
        if self.execution:
            return self.execution.aggressive_price((bar.bid.close + bar.ask.close) / 2, buy=side == -1)
        return bar.bid.close if side == 1 else bar.ask.close

    def protection_mark(self, bar, side):
        if self.execution:
            return self.execution.quote((bar.bid.close + bar.ask.close) / 2, buy=side == -1)
        return bar.bid.close if side == 1 else bar.ask.close

    def value_path(self, row, *, collect=False, intervention=None):
        risk = self.risk(row)
        blocked = self.protection(row, row.decision, row.decision + MINUTE)
        if blocked:
            return Trace(TradePath(blocked, risk))
        opening = opening_quote(self.minutes, row, execution=self.execution)
        if opening.fill is None:
            outcome = (cash(opening.status, opening.known_at) if opening.known_at
                       else unsupported(opening.status))
            return Trace(TradePath(outcome, risk))
        fill = opening.fill
        if fill.known_at > fill.start + MINUTE:
            return Trace(TradePath(unsupported("ENTRY_PUBLICATION_LATE"), risk))
        return _Position(self, row, fill, risk).run(collect, intervention)


class _Position:
    def __init__(self, engine, row, fill, risk):
        self.engine, self.row, self.fill, self.risk = engine, row, fill, risk
        self.side, self.stop = row.signal.side, row.signal.stop
        self.execution = engine.execution
        self.levels = engine._levels(row)
        self.multiplier = (self.execution.contract.point_value_usd if self.execution else
                           replay.INTENDED_USD / (STARTING_UNITS * fill.price))
        self.entry_fee = self._fee(fill.price, STARTING_UNITS)
        self.spread_drag = 0.0 if self.execution else STARTING_UNITS * self.multiplier * fill.spread / 2
        self.remaining = STARTING_UNITS
        self.exits: list[ExitFill] = []
        self.states: list[HeldState] = []
        self.furthest = None
        self.favorable = self.side * engine.minute_by_start[fill.start].bid.open
        self.partial_extrema = False
        self.reference = None
        self.discretionary = None
        self.intervention_status = None

    def _gross(self, price, units):
        return self.side * (price - self.fill.price) * self.multiplier * units

    def _fee(self, price, units):
        return (self.execution.fee_usd_per_side * units if self.execution else
                replay.FEE_RATE * self.multiplier * units * price)

    def _realize(self, bar, price, units, kind, context=None, *, intrabar=False):
        if self.execution is None:
            self.spread_drag += self.multiplier * units * (bar.ask.open - bar.bid.open) / 2
        event = None if self.execution or intrabar else bar.open_event_at
        self.exits.append(ExitFill(bar.start, bar.known_at, event, price, units, kind, context,
                                  self._gross(price, units), self._fee(price, units)))
        self.remaining -= units

    def _at_open(self, bar, price, quote):
        if self.side * (quote - self.stop) <= 0:
            self._realize(bar, price, self.remaining, "STOP_GAP")
            if self.discretionary:
                self.intervention_status = "STOP_AT_OPEN_PREEMPTED"
            return
        if self.reference is not None and self.reference[0] == bar.start:
            _, action, context = self.reference
            self._realize(bar, price, self.remaining if action == "CLOSE" else 1, action, context)
            self.reference = None
            if self.remaining == 0 and self.discretionary:
                self.intervention_status = "REFERENCE_ACTION_PREEMPTED"
                self.discretionary = None
        if self.discretionary is not None and self.discretionary[0] == bar.start:
            _, action, context = self.discretionary
            self.discretionary = None
            if self.remaining == 0 or (action == "REDUCE" and self.remaining < STARTING_UNITS):
                self.intervention_status = "REFERENCE_ACTION_PREEMPTED"
                return
            self._realize(bar, price, self.remaining if action == "CLOSE" else 1, action, context)
            self.intervention_status = "INTERVENTION_FILLED"

    def _observe(self, bar, collect, intervention):
        favorable = bar.bid.high if self.side == 1 else -bar.bid.low
        self.furthest = favorable if self.furthest is None else max(favorable, self.furthest)
        origin = bar.bid_high_from if self.side == 1 else bar.bid_low_from
        if bar.start > self.fill.start or (origin and origin >= bar.opening_at and not self.execution):
            self.favorable = max(favorable, self.favorable)
        else:
            self.partial_extrema = True
            self.favorable = max(self.side * bar.bid.close, self.favorable)
        points = self.engine.hold_states.get(bar.end)
        if points is None:
            return
        point, prior = points
        if self.reference is None:
            selected = context_action(point, prior, self.side, self.remaining, self.levels, self.furthest)
            if selected:
                self.reference = (bar.end + MINUTE, *selected)
        if collect:
            realized = sum(lot.gross_usd - lot.fee_usd for lot in self.exits) - self.entry_fee
            mark = self.engine._mark(bar, self.side)
            mark_net = realized + self._gross(mark, self.remaining) - self._fee(mark, self.remaining)
            self.states.append(HeldState(point, self.remaining, mark_net, self.favorable, self.partial_extrema,
                                         self.reference[1] if self.reference else None))
        if intervention is not None and intervention[0] == bar.end:
            action = intervention[1]
            if action not in ("CLOSE", "REDUCE") or (action == "REDUCE" and self.remaining != STARTING_UNITS):
                raise ValueError("Infeasible held action")
            context = _observed_context(point, prior, self.side, self.levels, self.furthest)
            self.discretionary = (bar.end + MINUTE, action, context)
            self.intervention_status = "INTERVENTION_PENDING"

    def run(self, collect, intervention):
        reason = "WINDOW_END"
        clock = self.fill.start
        while self.remaining:
            if clock not in self.engine.minute_by_start:
                break
            bar = self.engine.minute_by_start[clock]
            if bar is None or bar.known_at > clock + MINUTE:
                reason = "QUOTE_GAP"
                break
            quote, adverse, certain, market_price = self.engine._liquidation(bar, self.side)
            self._at_open(bar, market_price, quote)
            if self.remaining == 0:
                break
            if self.side * (adverse - self.stop) <= 0:
                if self.side * (certain - self.stop) > 0:
                    reason = "AMBIGUOUS_PROXY_STOP_TOUCH"
                    break
                pad = self.execution.scenario.slippage_ticks_per_side * TICK_POINTS if self.execution else 0.0
                self._realize(bar, self.stop - self.side * pad, self.remaining, "STOP_TOUCH", intrabar=True)
                if self.discretionary:
                    self.intervention_status = "INTRABAR_STOP_PREEMPTED"
                break
            self._observe(bar, collect, intervention)
            clock += MINUTE

        if self.remaining:
            outcome, stress = Outcome("CENSORED", reason, None, None, True), None
        else:
            fees = self.entry_fee + sum(lot.fee_usd for lot in self.exits)
            net = sum(lot.gross_usd for lot in self.exits) - fees
            known = max(self.fill.known_at, *(lot.known_at for lot in self.exits))
            outcome = Outcome("CLOSED", self.exits[-1].kind, known, net, True)
            stress = None if self.execution else net - self.spread_drag - fees
        if intervention is not None and self.intervention_status is None:
            raise ValueError("Held intervention did not reach the witnessed decision clock")
        path = TradePath(outcome, self.risk, self.fill, self.entry_fee, tuple(self.exits), stress)
        return Trace(path, tuple(self.states), self.intervention_status)
