"""Shared causal Shopster watch states and next-minute entry comparisons."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from importlib import import_module
from itertools import groupby
from typing import Protocol

from .adx import AdxTemaBands
from .futures_costs import FuturesExecution
from .shopster_sequence import Sequence, evaluate as sequence_at


# This copy in the verified handoff has importable namespace parents. Its
# core modules match the separate fx-baselines source bytes.
_REFERENCE = "framework.gcc-pm.source.FX.rd.shopster"
playbook = import_module(f"{_REFERENCE}.entry_playbook")
market = import_module(f"{_REFERENCE}.market")
indicators = import_module(f"{_REFERENCE}.indicators")
setups = import_module(f"{_REFERENCE}.setups")
expansion = import_module(f"{_REFERENCE}.expansion")
replay = import_module(f"{_REFERENCE}.replay")

_PIP, _TICK = 0.0001, 0.00001
_SIDE_ORDER = (1, -1)
_MINUTE = timedelta(minutes=1)


class SignalTape(Protocol):
    @property
    def pair(self) -> str: ...

    @property
    def minutes(self) -> int: ...

    @property
    def slots(self) -> tuple[market.Slot, ...]: ...


class ExecutionTape(SignalTape, Protocol):
    def next_index(self, stamp: datetime) -> int: ...


@dataclass(frozen=True, slots=True)
class _Anchor:
    point: indicators.Point
    approach: indicators.Point | None
    prior: indicators.Point | None
    available: datetime


@dataclass(frozen=True, slots=True)
class WatchState:
    signal: playbook.Assessment
    episode: str
    a_available: datetime
    b_available: datetime
    gate: str
    strict_route: str | None
    strict_reason: str
    early_route: str | None
    early_reason: str
    features: dict[str, float | None]
    sequence: Sequence | None = None

    @property
    def decision(self) -> datetime:
        return self.signal.clock

    @property
    def eligible(self) -> bool:
        return self.gate == "ELIGIBLE"


@dataclass(frozen=True, slots=True)
class WatchEnd:
    episode: str
    decision: datetime
    reason: str
    observed: bool


WatchEvent = WatchState | WatchEnd
EntryPolicy = Callable[[WatchState], bool]


def _episode(tape: SignalTape, side: int, watch: playbook._Watch) -> str:
    a = watch.origin.point.bar.start.isoformat()
    b = watch.bounce.bar.start.isoformat()
    return f"{tape.pair}/{tape.minutes}/{side}/{a}/{b}"


def _price_gate(watch: playbook._Watch, point: indicators.Point, side: int,
                wick_depth: float, close_depth: float, strict_reason: str) -> str:
    if strict_reason == "NO_PRIOR_DRIVE":
        return strict_reason
    if wick_depth < playbook.MIN_ENTRY_DEPTH:
        return "RETEST_SHALLOW"
    if not playbook._in_entry_zone(close_depth):
        return "OUTSIDE_DECISION_BAND"
    first = playbook._adverse(watch.origin.point, side)
    if playbook._adverse(watch.retest, side) < first and side * point.bar.bid.close <= first:
        return "AWAIT_LEVEL_RECLAIM"
    return "ELIGIBLE"


def _early_turn(watch: playbook._Watch, point: indicators.Point, previous: indicators.Point,
                points: dict[int, indicators.Point], side: int, gate: str) -> tuple[str | None, str]:
    if gate != "ELIGIBLE":
        return None, gate
    approach, retest = watch.origin.approach, watch.retest
    if approach is None or approach.ordinal not in points:
        return None, "APPROACH_UNAVAILABLE"
    incoming = min(side * points[i].macd for i in range(approach.ordinal, watch.bounce.ordinal + 1))
    if incoming >= 0 or side * retest.macd <= incoming:
        return None, "NO_WEAKER_SECOND_READING"
    close = side * point.bar.bid.close
    if (point.ordinal <= retest.ordinal or close <= side * point.bar.bid.open
            or close <= max(side * previous.bar.bid.close, side * retest.bar.bid.close)):
        return None, "AWAIT_PRICE_RESPONSE"
    main = side * point.macd
    if main <= side * previous.macd:
        return None, "AWAIT_MACD_TURN"
    return ("EARLY_PRE_ZERO" if main < 0 else "EARLY_TURN"), "CONFIRMED"


def _features(point: indicators.Point, history: deque, points: dict[int, indicators.Point],
              watch: playbook._Watch, side: int, frame: int, depth: float, stop: float,
              second: float, adx: dict) -> dict[str, float | None]:
    geometry = setups.Geometry(watch.origin.point, watch.retest, stop, depth)
    values = setups._features(point, tuple(history)[-6:], side, frame, geometry, -1, None)
    features = dict.fromkeys(setups.LTF) if values is None else dict(zip(setups.LTF, values, strict=True))
    scale = point.tr20
    approach = watch.origin.approach
    drive, efficiency = None, None
    if approach is not None and approach.ordinal in points:
        start, end = approach.ordinal, watch.origin.point.ordinal
        closes = [points[i].bar.bid.close for i in range(start, end + 1)]
        total = sum(abs(b - a) for a, b in zip(closes, closes[1:]))
        if total > 0:
            efficiency = abs(closes[-1] - closes[0]) / total
        if scale:
            drive = (playbook._favorable(approach, side) - playbook._adverse(watch.origin.point, side)) / scale
    features.update(
        drive_tr20=drive,
        approach_efficiency=efficiency,
        reaction_tr20=watch.reaction / scale if scale else None,
        bars_b_to_c=float(watch.retest.ordinal - watch.bounce.ordinal),
        incoming_macd_tr20=watch.incoming / scale if scale and watch.incoming is not None else None,
        macd_recovery_tr20=watch.recovery / scale if scale else None,
        second_macd_tr20=second / scale if scale else None,
        **adx,
    )
    return features


def watch_events(tape: SignalTape, *, pip: float = _PIP, tick: float = _TICK,
                 record_features: bool = True, check_sequence: bool = False) -> Iterator[WatchEvent]:
    """Keep the watch independent of any policy's confirmation or fill."""
    if not 0 < tick <= pip < float("inf"):
        raise ValueError("invalid price increments")
    history: deque[indicators.Point] = deque(maxlen=7)
    points: dict[int, indicators.Point] = {}
    turns: dict[int, _Anchor] = {}
    watches: dict[int, tuple[playbook._Watch, datetime]] = {}
    previous = None
    adx = AdxTemaBands()
    for snapshot in indicators.snapshots(tape.slots, tape.minutes):
        point = snapshot.point
        if point is None or (previous is not None and (
            point.ordinal != previous.ordinal + 1 or point.segment_from != previous.segment_from
            or point.bar.start != previous.bar.end
        )):
            for side, (watch, _) in watches.items():
                yield WatchEnd(_episode(tape, side, watch), snapshot.decision, "CLOCK_BREAK", False)
            history.clear()
            points.clear()
            turns.clear()
            watches.clear()
            previous = None
            adx = AdxTemaBands()
        if point is None:
            continue

        bid = point.bar.bid
        trend = asdict(adx.update(bid.high, bid.low, bid.close)) if record_features else {}
        history.append(point)
        points[point.ordinal] = point
        points.pop(point.ordinal - 2 * playbook.MAX_SETUP_BARS - 7, None)
        if len(history) < 7:
            previous = point
            continue
        known = tuple(history)
        pivots = [side for side in _SIDE_ORDER if playbook._confirmed_turn(known, side)]
        if len(pivots) == 1:
            direction = pivots[0]
            side = -direction
            pivot = known[3]
            opposite, old_turn = turns.get(side), turns.get(direction)
            if opposite is not None:
                a = opposite.point
                leg = playbook._favorable(pivot, side) - playbook._adverse(a, side)
                retired = watches.pop(side, None)
                if retired is not None:
                    yield WatchEnd(_episode(tape, side, retired[0]), point.bar.end, "PIVOT_REPLACED", True)
                if (pivot.ordinal - a.ordinal <= playbook.MAX_SETUP_BARS and pivot.wilder14 is not None
                        and leg >= max(3 * pip, pivot.wilder14)):
                    approach = opposite.approach
                    incoming = None
                    if approach is not None and approach.ordinal in points:
                        incoming = min(side * points[i].macd for i in range(approach.ordinal, a.ordinal + 1))
                    recovery = max(side * points[i].macd for i in range(a.ordinal + 1, pivot.ordinal + 1))
                    latest = min(known[4:], key=lambda row: (playbook._adverse(row, side), -row.ordinal))
                    watches[side] = playbook._Watch(opposite, pivot, latest, leg, incoming, recovery), point.bar.end
            turns[direction] = _Anchor(
                pivot, None if opposite is None else opposite.point,
                None if old_turn is None else old_turn.point, point.bar.end,
            )

        for side, (watch, available) in tuple(watches.items()):
            episode = _episode(tape, side, watch)
            first = watch.origin.point
            if (point.ordinal - first.ordinal > playbook.MAX_SETUP_BARS
                    or point.ordinal - watch.retest.ordinal > playbook.MAX_CONFIRMATION_BARS):
                del watches[side]
                yield WatchEnd(episode, point.bar.end, "WATCH_EXPIRED", True)
                continue
            adverse = playbook._adverse
            if adverse(point, side) <= adverse(watch.retest, side):
                watch.retest = point
            c = watch.retest
            edge = playbook._favorable(watch.bounce, side)
            depth = playbook._retracement(edge, watch.reaction, adverse(c, side))
            close_depth = playbook._retracement(edge, watch.reaction, side * bid.close)
            second, strict, reason = playbook._retest(watch, point, previous, points, side, pip)
            gate = _price_gate(watch, point, side, depth, close_depth, reason)
            early, early_reason = _early_turn(watch, point, previous, points, side, gate)
            stop = expansion.round_to_tick(side * (min(adverse(first, side), adverse(c, side))
                                                   - max(tick, .10 * c.wilder14)), tick)
            signal = playbook.Assessment(
                tape.pair, tape.minutes, side, point, first, watch.bounce, c,
                depth, watch.incoming, second, stop, (), gate,
            )
            features = (_features(point, history, points, watch, side, tape.minutes, depth, stop, second, trend)
                        if record_features else {})
            sequence = (sequence_at(points, watch.origin.approach, first, watch.bounce, c, point, side, tick)
                        if check_sequence and gate == "ELIGIBLE" else None)
            yield WatchState(
                signal, episode, watch.origin.available, available, gate,
                strict if gate == "ELIGIBLE" else None, reason,
                early, early_reason,
                features, sequence,
            )
            if side * bid.close > edge:
                del watches[side]
                yield WatchEnd(episode, point.bar.end, "REACTION_CROSSED", True)
        previous = point


def strict_policy(row: WatchState) -> bool:
    return row.strict_route is not None


def early_policy(row: WatchState) -> bool:
    return row.early_route is not None


def sequence_policy(row: WatchState) -> bool:
    return row.sequence is not None and row.sequence.ready


RULE_POLICIES = (("strict", strict_policy), ("earlier", early_policy))


@dataclass(frozen=True, slots=True)
class Opening:
    status: str
    known_at: datetime | None
    fill: replay.Fill | None = None
    depth: float | None = None
    reference_midpoint: float | None = None


def opening_quote(minutes: ExecutionTape, row: WatchState, *, execution: FuturesExecution | None = None) -> Opening:
    """Bind the declared minute and executable side before replaying a trade."""
    signal = row.signal
    if minutes.minutes != 1 or signal.pair != minutes.pair:
        raise ValueError("entry requires the matching minute tape")
    if execution is not None and execution.contract.proxy != signal.pair:
        raise ValueError("execution contract must match its project CFD proxy")
    if not row.eligible:
        return Opening(row.gate, row.decision)
    index = minutes.next_index(row.decision)
    if index == len(minutes.slots) or minutes.slots[index].start != row.decision + _MINUTE:
        return Opening("ENTRY_SLOT", None)
    bar = minutes.slots[index].bar
    if bar is None:
        return Opening("ENTRY_EVIDENCE", None)
    if not bar.open_fill and (execution is None or bar.ask.open != bar.bid.open):
        return Opening("ENTRY_QUOTE", None)
    buy = signal.side == 1
    midpoint = None
    if execution is None:
        stopped = bar.stop_hits(signal.side, signal.stop)[0]
        price = bar.ask.open if buy else bar.bid.open
    else:
        midpoint = (bar.bid.open + bar.ask.open) / 2
        opposing_quote = execution.quote(midpoint, buy=not buy)
        stopped = signal.side * (opposing_quote - signal.stop) <= 0
        price = execution.aggressive_price(midpoint, buy=buy)
    if stopped:
        return Opening("STOP_BREACHED_AT_OPEN", bar.known_at, reference_midpoint=midpoint)
    depth = signal.depth_at(price)
    if not playbook._in_entry_zone(depth):
        return Opening("ENTRY_OUTSIDE_ZONE", bar.known_at, depth=depth, reference_midpoint=midpoint)
    if execution is None:
        fill = replay._fill(bar, price, signal.pair, buy=buy)
    else:
        fill = replay.Fill(bar.start, bar.known_at, price, None, None, None, execution.spread_points, None)
    return Opening("FILLED", bar.known_at, fill, depth, midpoint)


def attempts(rows: Iterable[WatchState], policy: EntryPolicy) -> Iterator[tuple[WatchState, bool]]:
    """One attempt per episode. Flag simultaneous candidates for the book."""
    consumed: set[str] = set()
    for _, group in groupby(rows, key=lambda row: row.decision):
        selected = [row for row in group if row.eligible and row.episode not in consumed and policy(row)]
        conflict = len(selected) > 1
        for row in selected:
            consumed.add(row.episode)
            yield row, conflict
