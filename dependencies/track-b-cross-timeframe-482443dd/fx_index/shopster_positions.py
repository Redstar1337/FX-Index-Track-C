"""Shopster reference exits and contract cash accounting on paired minutes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .futures_costs import FuturesExecution, TICK_POINTS
from .shopster import ExecutionTape, SignalTape, WatchState, expansion, indicators, opening_quote, playbook, replay
from .shopster_replay import Outcome


REFERENCE_POLICY = "context_reference_v1"
STARTING_UNITS = 2


@dataclass(frozen=True, slots=True)
class Context:
    clock: datetime
    close: float
    macd: float
    pressure: float
    macd_change: float
    k: float | None
    d: float | None
    favorable_since_entry: float
    given_back_ratio: float | None
    ema_adverse: bool | None
    rads_adverse: bool | None


@dataclass(frozen=True, slots=True)
class HeldDecision:
    point: indicators.Point
    prior: indicators.Point
    side: int
    units: int
    levels: tuple[float | None, ...]
    furthest: float
    entry: replay.Fill
    reference_action: str | None


@dataclass(frozen=True, slots=True)
class ExitFill:
    slot: datetime
    known_at: datetime
    event_at: datetime | None
    price: float
    units: int
    kind: str
    context: Context | None
    gross_usd: float
    fee_usd: float


@dataclass(frozen=True, slots=True)
class TradePath:
    outcome: Outcome
    risk_usd: float | None
    entry: replay.Fill | None = None
    entry_fee_usd: float = 0.0
    exits: tuple[ExitFill, ...] = ()
    stress_net_usd: float | None = None

    @property
    def gross_usd(self) -> float | None:
        return sum(lot.gross_usd for lot in self.exits) if self.outcome.status == "CLOSED" else None

    @property
    def fees_usd(self) -> float:
        return self.entry_fee_usd + sum(lot.fee_usd for lot in self.exits)


def _observed_context(point, prior, side, levels, furthest):
    close = point.bar.bid.close
    macd_change = side * (point.macd - prior.macd)
    ema_adverse = side * (close - point.ema174) < 0 if point.ordinal >= 174 else None
    rads_adverse = None
    if point.k is not None and point.d is not None and prior.k is not None:
        rads_adverse = side * (point.k - point.d) < 0 and side * (point.k - prior.k) < 0
    given_back = next((ratio for ratio, level in reversed(tuple(zip(expansion.RATIOS, levels, strict=True)))
                       if level is not None and side * close < side * level <= furthest), None)
    return Context(point.bar.end, close, point.macd, side * point.pressure, macd_change, point.k, point.d,
                   side * furthest, given_back, ema_adverse, rads_adverse)


def context_action(point, prior, side: int, units: int, levels, furthest: float) -> tuple[str, Context] | None:
    if (side * (point.macd - prior.macd) >= 0 or side * point.pressure >= 0
            or side * (point.bar.bid.close - prior.bar.bid.close) >= 0):
        return None
    context = _observed_context(point, prior, side, levels, furthest)
    if context.ema_adverse or context.rads_adverse:
        return "CLOSE", context
    if units > 1 and context.given_back_ratio is not None:
        return "REDUCE", context
    return None


class ReferenceReplay:
    def __init__(self, minutes: ExecutionTape, candles: SignalTape,
                 execution: FuturesExecution | None, *, tick: float) -> None:
        if minutes.minutes != 1 or minutes.pair != candles.pair:
            raise ValueError("position replay needs matching minute and decision tapes")
        if execution is not None and execution.contract.proxy != minutes.pair:
            raise ValueError("position replay needs the matching futures contract")
        self.minutes = minutes
        self.execution = execution
        self.tick = tick
        self.hold_states = {}
        previous = None
        for snap in indicators.snapshots(candles.slots, candles.minutes):
            point = snap.point
            if point is not None and previous is not None and previous.bar.end == point.bar.start:
                self.hold_states[point.bar.end] = (point, previous)
            previous = point

    def risk(self, row: WatchState) -> float | None:
        signal = row.signal
        close = signal.decision.bar.bid.close
        distance = signal.side * (close - signal.stop)
        value = (self.execution.contract.point_value_usd * STARTING_UNITS if self.execution
                 else replay.INTENDED_USD / close)
        return distance * value if distance > 0 else None

    def _liquidation(self, bar, side: int) -> tuple[float, float, float, float]:
        """Return open quote, possible and certain adverse bounds, and open fill."""
        if self.execution is None:
            quote = bar.bid if side == 1 else bar.ask
            extreme = quote.low if side == 1 else quote.high
            return quote.open, extreme, extreme, quote.open
        mid = (bar.bid.open + bar.ask.open) / 2
        shift = -side * self.execution.spread_points / 2
        cross = (bar.bid.low + bar.ask.high, bar.bid.high + bar.ask.low)
        extreme = ((bar.bid.low + bar.ask.low) / 2 if side == 1
                   else (bar.bid.high + bar.ask.high) / 2)
        assured = (min(cross) if side == 1 else max(cross)) / 2
        return mid + shift, extreme + shift, assured + shift, self.execution.aggressive_price(mid, buy=side == -1)

    def _levels(self, row: WatchState) -> tuple[float | None, ...]:
        signal = row.signal
        start = playbook._adverse(signal.first, signal.side)
        end = playbook._favorable(signal.bounce, signal.side)
        return expansion.ExpansionBasis(signal.side * start, end - start, self.tick).levels(signal.side)

    def path(self, row: WatchState, *, adjust=None) -> TradePath:
        signal = row.signal
        risk = self.risk(row)
        opening = opening_quote(self.minutes, row, execution=self.execution)
        if opening.fill is None:
            cash = opening.known_at is not None
            outcome = Outcome("ENTRY_NONFILL" if cash else "UNSUPPORTED", opening.status, opening.known_at,
                              0.0 if cash else None)
            return TradePath(outcome, risk, stress_net_usd=outcome.net if self.execution is None else None)

        fill = opening.fill
        side, stop = signal.side, signal.stop
        levels = self._levels(row)
        execution = self.execution
        multiplier = (execution.contract.point_value_usd if execution else
                      replay.INTENDED_USD / (STARTING_UNITS * fill.price))
        entry_fee = (execution.fee_usd_per_side * STARTING_UNITS if execution else
                     replay.FEE_RATE * replay.INTENDED_USD)
        spread_drag = 0.0 if execution else STARTING_UNITS * multiplier * fill.spread / 2
        remaining = STARTING_UNITS
        exits = []
        pending = None
        furthest = None

        def realize(bar, price, units, kind, context, intrabar=False):
            nonlocal remaining, spread_drag
            gross = side * (price - fill.price) * multiplier * units
            fee = (execution.fee_usd_per_side * units if execution else
                   replay.FEE_RATE * multiplier * units * price)
            if execution is None:
                spread_drag += multiplier * units * (bar.ask.open - bar.bid.open) / 2
            event = None if execution or intrabar else bar.open_event_at
            exits.append(ExitFill(bar.start, bar.known_at, event, price, units, kind, context, gross, fee))
            remaining -= units

        first = self.minutes.next_index(row.decision)
        slots = self.minutes.slots
        reason = "WINDOW_END"
        for index in range(first, len(slots)):
            bar = slots[index].bar
            if bar is None:
                reason = "QUOTE_GAP"
                break
            quote, adverse, assured, market_price = self._liquidation(bar, side)
            if side * (quote - stop) <= 0:
                realize(bar, market_price, remaining, "STOP_GAP", None)
                break
            if pending is not None and pending[0] == index:
                _, action, context = pending
                realize(bar, market_price, remaining if action == "CLOSE" else 1, action, context)
                pending = None
                if remaining == 0:
                    break
            if side * (adverse - stop) <= 0:
                pad = execution.scenario.slippage_ticks_per_side * TICK_POINTS if execution else 0.0
                kind = "STOP_TOUCH_BOUND" if side * (assured - stop) > 0 else "STOP_TOUCH"
                realize(bar, stop - side * pad, remaining, kind, None, intrabar=True)
                break

            favorable = bar.bid.high if side == 1 else -bar.bid.low
            furthest = favorable if furthest is None else max(furthest, favorable)
            context_points = self.hold_states.get(bar.end)
            if pending is None and context_points is not None:
                selected = context_action(*context_points, side, remaining, levels, furthest)
                if adjust is not None:
                    point, prior = context_points
                    action = adjust(HeldDecision(point, prior, side, remaining, levels, furthest, fill,
                                                 selected[0] if selected else None))
                    if action is not None:
                        if selected is not None or action not in ("CLOSE", "REDUCE") or remaining <= 1:
                            raise ValueError("an experimental exit may act only when reference holds both units")
                        selected = action, _observed_context(point, prior, side, levels, furthest)
                if selected is not None:
                    pending = (self.minutes.next_index(bar.end), *selected)

        if remaining:
            return TradePath(Outcome("CENSORED", reason, None, None, True), risk, fill, entry_fee, tuple(exits))
        fees = entry_fee + sum(lot.fee_usd for lot in exits)
        net = sum(lot.gross_usd for lot in exits) - fees
        mature = max(fill.known_at, *(lot.known_at for lot in exits))
        stress = None if execution else net - spread_drag - fees
        return TradePath(Outcome("CLOSED", exits[-1].kind, mature, net, True), risk, fill, entry_fee, tuple(exits), stress)
