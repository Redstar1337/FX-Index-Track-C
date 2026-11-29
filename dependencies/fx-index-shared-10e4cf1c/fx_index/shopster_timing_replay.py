"""Shopster position availability and stop-only price progress evidence."""

from dataclasses import dataclass
from datetime import datetime

from .futures_costs import TICK_POINTS
from .shopster import opening_quote, replay
from .shopster_action_replay import ActionReplay, Trace, _Position, cash
from .shopster_development import MINUTE
from .shopster_positions import STARTING_UNITS, TradePath


PROGRESS_LEVELS = (0.0, 0.5, 1.0, 2.0)
_PREORDER_UNKNOWN = {"POSSIBLE_PROTECTION_BEFORE_ORDER", "PROTECTION_MINUTE_UNAVAILABLE"}


@dataclass(frozen=True, slots=True)
class OrderEvidence:
    trace: Trace
    flat_at: datetime | None
    flat_reason: str


class _SurvivingBranch:
    """Of the possible paths after an ambiguous stop, only one can still be open."""

    def __init__(self, engine):
        self.execution = engine.execution
        self.minute_by_start = engine.minute_by_start
        self.hold_states = engine.hold_states
        self._levels = engine._levels
        self._mark = engine._mark
        self._quotes = engine._liquidation

    def _liquidation(self, bar, side):
        quote, _, certain, market = self._quotes(bar, side)
        return quote, certain, certain, market


class TimingReplay(ActionReplay):
    def order(self, row, *, collect=False, intervention=None):
        trace = self.value_path(row, collect=collect, intervention=intervention)
        trade = trace.trade
        outcome = trade.outcome
        if outcome.matured is not None:
            return OrderEvidence(trace, outcome.matured, "OBSERVED_RESOLUTION")

        fill = trade.entry
        if outcome.reason in _PREORDER_UNKNOWN:
            opening = opening_quote(self.minutes, row, execution=self.execution)
            if opening.known_at is not None and opening.known_at <= row.decision + 2 * MINUTE:
                fill = opening.fill
                if fill is None:
                    # Both histories have no position when the designated opening cannot fill.
                    result = cash("NO_FILL_CONFIRMED_AT_OPENING", opening.known_at)
                    return OrderEvidence(Trace(TradePath(result, trade.risk_usd)), result.matured,
                                         "OPENING_RULES_OUT_ANY_FILL")
        elif outcome.reason != "AMBIGUOUS_PROXY_STOP_TOUCH":
            return OrderEvidence(trace, None, "FLAT_UNOBSERVED")

        if fill is not None:
            branch = _Position(_SurvivingBranch(self), row, fill, trade.risk_usd)
            latest = branch.run(False, intervention).trade.outcome
            if latest.status == "CLOSED":
                return OrderEvidence(trace, latest.matured, "ALL_SUPPORTED_PATHS_FLAT")
        return OrderEvidence(trace, None, "FLAT_UNOBSERVED")

    def price_progress(self, row, trade, risk):
        """Witness after-cost barriers before original protection on a stop-only path."""
        fill = trade.entry
        if fill is None:
            raise ValueError("Progress requires a witnessed entry")
        side, stop = row.signal.side, row.signal.stop
        thresholds = {
            level: _threshold(fill.price, trade.entry_fee_usd, side, level * risk, self.execution)
            for level in PROGRESS_LEVELS
        }
        pending = {level: _Barrier() for level in thresholds}
        results = {}
        clock = fill.start
        while pending:
            bar = self.minute_by_start.get(clock)
            if bar is None or bar.known_at > clock + MINUTE:
                break
            opening, adverse, certain_stop, _ = self._liquidation(bar, side)
            favorable_open, certain_favorable, possible_favorable = _favorable(bar, side, self.execution)
            for level, barrier in tuple(pending.items()):
                threshold = thresholds[level]
                if side * (opening - stop) <= 0:
                    status = barrier.observe(False, True, False, True)
                elif favorable_open >= threshold:
                    status = barrier.observe(True, False, True, False)
                else:
                    status = barrier.observe(possible_favorable >= threshold, side * (adverse - stop) <= 0,
                                             certain_favorable >= threshold, side * (certain_stop - stop) <= 0)
                if status:
                    results[level] = {"status": status, "known_at": bar.known_at}
                    del pending[level]
            clock += MINUTE
        for level in pending:
            results[level] = {"status": "CENSORED", "known_at": None}
        return {str(level): results[level] for level in PROGRESS_LEVELS}


def _threshold(entry, entry_fee, side, payoff, execution):
    if execution:
        multiplier = STARTING_UNITS * execution.contract.point_value_usd
        price_cost = execution.spread_points / 2 + execution.scenario.slippage_ticks_per_side * TICK_POINTS
        return side * entry + (2 * entry_fee + payoff) / multiplier + price_cost
    multiplier = replay.INTENDED_USD / entry
    liquidation = (side * entry + (entry_fee + payoff) / multiplier) / (side - replay.FEE_RATE)
    return side * liquidation


def _favorable(bar, side, execution):
    if execution is None:
        quote = bar.bid if side == 1 else bar.ask
        edge = quote.high if side == 1 else -quote.low
        return side * quote.open, edge, edge
    cross_a = side * (bar.bid.low + bar.ask.high) / 2
    cross_b = side * (bar.bid.high + bar.ask.low) / 2
    outer = ((bar.bid.high + bar.ask.high) / 2 if side == 1 else -(bar.bid.low + bar.ask.low) / 2)
    return side * (bar.bid.open + bar.ask.open) / 2, max(cross_a, cross_b), outer


@dataclass(slots=True)
class _Barrier:
    could_hit: bool = False
    could_stop: bool = False

    def observe(self, possible_hit, possible_stop, certain_hit, certain_stop):
        self.could_hit |= possible_hit
        self.could_stop |= possible_stop
        if self.could_hit and self.could_stop:
            return "AMBIGUOUS"
        if certain_hit:
            return "REACHED"
        if certain_stop:
            return "STOPPED"
        return None
